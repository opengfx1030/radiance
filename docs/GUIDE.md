# User & Operator Guide

This guide covers installing, configuring, tuning, querying and operating Radiance. For multi-model fleet scheduling see [`docs/MULTIMODEL.md`](MULTIMODEL.md); for CLI tools see [`docs/TOOLS.md`](TOOLS.md); for Docker see [`docs/DOCKER.md`](DOCKER.md).

---

## 1. Install & Build

### Docker (Recommended)

```sh
docker pull stilldeadcode/radiance
git clone https://codeberg.org/StillDeadcode/radiance.git
cp -r radiance/deploy ~/radiance-deploy && cd ~/radiance-deploy/compose
cp .env.example .env                 # then fill it in: the API key, models directory and device groups are required
docker compose -f tp2.yaml up -d
```

See [`docs/DOCKER.md`](DOCKER.md) for standalone `docker run` flags, seccomp profiles and custom `GPU_TARGETS`.

### From Source

Requires Linux, git, CMake 3.21+ (3.25+ for `ctest --preset`), Ninja, C++20 (tested with ROCm 10.1's `clang`), and ROCm 10.1 or 7.2 for GPU kernels.

```sh
./build.sh                                                # attached GPUs + fast tests
./build.sh --no-hip                                       # CPU host backend only (libavx)
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'  # cross-compile
```

To install into a prefix (which bakes in the default plugin search path):

```sh
cmake -S . -B build -G Ninja -DCMAKE_INSTALL_PREFIX=/opt/radiance
cmake --build build && cmake --install build
```

When running directly from a build directory, point `RADIANCE_HOME` at the plugins:

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
```

> **ROCm 10.1 note:** stock LLVM 24 does not pair VOPD instructions the same way on every compile, so a source build turns the pairing off, which costs 1.4 to 3.5% on the fp8 prefill tiles. The Docker image patches LLVM (`docker/llvm-vopd-pairing.patch`) and enables `-DRAD_HIP_VOPD_REPEATABLE=ON`, so kernel timings from a source build do not compare directly with the image's. Passing that option with an unpatched LLVM 24 turns pairing back on, but two builds of the same source may then hold different device code and run at different speeds.

---

## 2. Configuration (`radiance.yaml`)

Radiance takes a single YAML file:

```sh
radiance --config radiance.yaml --check   # validate the file and list its models (opens no model file)
radiance --config radiance.yaml           # serve
```

Pre-2.0 CLI flags are rejected with their YAML equivalent; use `rad-yaml <flags> > radiance.yaml` to convert them.

### Minimal Single-Model Config

```yaml
server:
  host: 0.0.0.0
  port: 8000
  api-key-env: RADIANCE_API_KEY

memory:
  gpu-headroom-mib: 96

models:
  qwen3.8-27b:
    model: /srv/models/rad/qwen3.8-27b-iq8r-dflash.rad   # or HF repo id: StillDeadcode/...
    tp: 2
    max-num-seqs: 32
    max-model-len: 200000
    kv-cache-dtype: i8
```

`api-key-env` names an environment variable: export `RADIANCE_API_KEY` first, since `--check` and the server both refuse the file while it is unset or empty.

`model` accepts a local `.rad` container, an unquantised Hugging Face checkpoint directory, or a Hugging Face repo ID (fetched via `scripts/hfget.sh` into `server.download-dir`, defaulting to `~/.cache/radiance/hf`).

### Key Reference

Run `radiance --help` for the complete schema. Most commonly used keys:

#### `server:`
| Key | Default | Purpose |
|---|---|---|
| `host`, `port` | `0.0.0.0`, `8000` | Listen address and port (set `127.0.0.1` or `api-key`/`api-key-env` if not on a trusted network) |
| `api-key` / `api-key-env` | none | Require `Authorization: Bearer` or `X-Api-Key` (except `/health`, `/ping`, `/`) |
| `radiance-home` | install prefix | Colon-separated plugin search paths (`kernels/`, `architectures/`, `quantizers/`) |
| `kernels` | all found | Comma/colon-separated kernel library load order (first wins) |
| `download-dir` | `~/.cache/radiance/hf` | Cache directory for Hugging Face repo IDs |
| `log` | `info` | `info`, `debug` or `trace` |
| `max-body-mib` | `512` | Max HTTP request body (base64 images/video) |
| `allow-host`, `trusted-proxy` | — | Loopback Host allowlist and proxy CIDR list for `X-Forwarded-For` |
| `no-cors` | `false` | Disable CORS headers |
| `DO_NOT_USE_UNLESS_YOU_KNOW_WHAT_YOU_ARE_DOING_enable_remote_dashboard_access_without_apikey` | `false` | **Trusted LAN only.** With no API key, opens read-only dashboard and status routes (`GET` `/diagnostics`, `/admin/fleet`, `/history`, `/admin/control-vector(s)`, model paths) to any client that can reach the port; mutating admin routes (`POST`/`DELETE` `/admin/*`, `/reset_prefix_cache`, LoRA load/unload, session deletes) still require loopback, and foreign-`Origin` requests are refused. A startup error together with `api-key`/`api-key-env`; every start logs a `WARNING` block |
| `live` | `false` | Live terminal status view |

#### Top level
| Key | Default | Purpose |
|---|---|---|
| `plugin-options` | none | Settings the plugins declare, `{plugin: {key: value}}`, server-wide; a model's own `plugin-options` override them (see [Plugin options](#plugin-options)) |

#### `memory:` and `cards:`
| Key | Default | Purpose |
|---|---|---|
| `cards` | `all` | `all` or card index list `[0, 1]` |
| `gpu-headroom-mib` | `96` | VRAM left free per card (mutually exclusive with `gpu-memory-mib`) |
| `gpu-memory-mib` | auto | Fixed VRAM budget per card |
| `host-mib` / `host-headroom-mib` | auto / `4096` | Pinned host RAM cap or reserve left for OS |
| `host-floor-mib` | `8192` | Host RAM a fleet of more than one model keeps free beside what it pins (`2048` or more; lowering it risks a host that stops responding while models swap) |
| `disk-tier` | none | Directory for prefix-cache disk tier and parked models |
| `queue-reserve` | `8` | Hardware queues reserved on each selected card when a model loads, not at idle startup (`0..24`, ~41 MiB each; `0` disables idle queue pre-opening) |
| `pinned-numa-node` | nearest card | NUMA node preference (or binding) for pinned host pools |
| `pinned-numa-policy` | `prefer` | `prefer` (`MPOL_PREFERRED`) or `bind` (`MPOL_BIND` to reclaim clean local page cache instead of spilling to a remote NUMA node) |

#### `scheduler:` (fleet & concurrency)
| Key | Default | Purpose |
|---|---|---|
| `max-in-flight` | omitted (unlimited) | Live global cap on concurrent in-flight requests (`1..4096`; adjust live via `POST /admin/max-in-flight` or per-model via `POST /admin/models/:name/max-in-flight`) |
| `swap-hold` | `0s` | Hold a busy model resident for at least this duration before swapping |
| `load-timeout`, `drain-timeout` | `300s`, `30s` | Worker load and drain timeouts |
| `warm-up` | `true` | Warm models at load |

#### `models.<id>:` (per-model keys)
| Key | Default | Purpose |
|---|---|---|
| `model` | required | Path to `.rad` container, HF checkpoint dir, or HF repo ID |
| `tp` | `1` | Tensor-parallel world size (`1`, `2`, `3`, `4`, `8`) |
| `tp-wire` | `exact` | `exact` or `wht6` (lossy int8/WHT6 all-reduce above `tp-wire-min-kb`) |
| `max-model-len` | model max | Maximum context length in tokens |
| `max-num-seqs` | `32` | Maximum concurrent sequences (reduce to `4`–`8` on large hybrid/MoE models) |
| `max-num-batched-tokens` | `2048` | Prefill chunk budget per step; with linear-attention state a chunk also ends at each `checkpoint-interval` (see Prefill Chunking in section 3) |
| `prefill-span` / `prefill-span-min` | `1` / `auto` | Checkpoint intervals one step may carry when a single prompt prefills alone, and the shortest prompt that uses them; needs a `max-num-batched-tokens` of that many intervals |
| `kv-cache-dtype` | `bf16` | `bf16`, `i8`, `i6r` (rotated 6-bit), `i4r` (rotated 4-bit), or `fp8` |
| `state-cache-dtype` | `f32` | `f32` or `f16` for linear-attention / delta-net recurrent state |
| `checkpoint-dtype` | `f32` | `f32`, `bf16` or `f16` for recurrent-state snapshots (the live state stays f32) |
| `placement` | `auto` | `all_vram`, `layer_offload`, `expert_tiered` (heat-driven MoE expert offload), or `auto` |
| `prefill-staging` | `on` | `on` stages host-pooled experts into the VRAM staging ring during prefill; `off` reads them in place over the link and returns the ring VRAM to resident experts |
| `host-pool-mib` | auto | Total pinned host RAM for tiered weights (split evenly across ranks) |
| `weights-disk-tier` | `false` | Stream cold weights from disk (for models larger than VRAM + RAM) |
| `vision-tower-placement` | `auto` | Set `ram` to keep vision/audio encoders in host RAM and free VRAM for KV (one copy shared across TP ranks), or `disk` to leave them in the container until a picture arrives: each encode then reads them into host memory (about 1 s for 3 GiB on NVMe), holds them for the next turn (`RADIANCE_TOWER_DISK_HOLD_MS`, 30000) and releases them, so they cost no VRAM and no host RAM between pictures |
| `num-speculative-tokens` | `auto` | Draft depth (`0` disables drafter; `auto` uses container's drafter) |
| `draft-window` | `fixed` | `fixed` (deterministic) or `adaptive` speculative window (nondeterministic even at temperature 0 because verify width varies across steps) |
| `reply-snapshot` | `off` | On a model with sliding-window attention, also snapshot the window where a reply ends, so the next turn does not compute the reply again. Needs `prefix-resume: nearest` and one GPU |
| `checkpoint-draft-window` | `false` | Include a block drafter's sliding-window KV in linear-state checkpoints so prefix hits restore it instead of re-prefilling it |
| `draft-coupling` | off / implied | Maximal-coupling verification; `draft-depth: adaptive` and `draft-verify: traversal|block` switch it on automatically |
| `draft-verify` | token | `token`, `block`, or `traversal`; `draft-depth: adaptive` defaults to traversal unless token/block is explicit |
| `draft-hybrid` | `on` | Prompt-lookup hybrid beside a chain drafter; same output law, lookup proposal at long matches where it expects more accepted tokens than the head |
| `draft-depth` | fixed | `fixed` or `adaptive`; adaptive switches coupling+traversal on and cuts the chain at `draft-depth-stop` |
| `draft-depth-lawless` | `0` (off) | Cap per-row verify depth on a coupled block drafter with no draft tree (`1..16`) |
| `spec-ngram` / `spec-ngram-max` | `0` | Prompt-lookup n-gram drafting |
| `spec-ngram-cost` | `0` (measured) | Cost of a lookup draft row in percent of a plain step. Measured, the drafted rows follow the clock; given (or `6` under `deterministic`), a repeated run drafts the same rows |
| `prefix-cache-mib` | auto | Host RAM budget for evicted prefix-cache blocks & checkpoints |
| `prefix-cache-ttl` | `3600` | Seconds a cached conversation no request uses is kept, in VRAM or host memory (`0` keeps it until the memory is wanted) |
| `prefix-cache-save` | off | File the host tier and checkpoints are written to on a graceful stop and loaded from (then deleted) at the next start; raise the stop timeout to cover the write |
| `prefix-cache-ttl-stop` | off | With `prefix-cache-save`: unload an idle model gracefully at `prefix-cache-ttl` (drain, then save the cache) instead of expiring its cached conversations; the next request loads it again. A one-model process exits after the unload; a pinned or held model is not unloaded |
| `checkpoint-interval` | `2048` | Token interval between linear-attention state checkpoints |
| `sched-max-wait-ms` | `120000` | Maximum wait before aging ahead of its priority; admission is throughput-first (least remaining prefill after the prefix-cache hit) |
| `kv-resident` / `kv-host-tokens` | off | Host-authoritative KV streaming bounds ([`docs/KV-STREAMING.md`](KV-STREAMING.md)) |
| `prefill-model` | none | Offload prompt prefill to another model of the same container on disjoint cards ([`docs/DISAGG.md`](DISAGG.md)) |
| `handoff-pool-mib` | `0` (off) | Pinned host memory (MiB) on the prefill model for KV parcels in flight ([`docs/DISAGG.md`](DISAGG.md)) |
| `handoff-p2p-mib` | `0` (off) | Per-card VRAM staging (MiB) on the decode model for direct GPU-to-GPU P2P handoff ([`docs/DISAGG.md`](DISAGG.md)) |
| `handoff-min-tokens` | `1024` | Minimum uncached prefix length eligible for disaggregated prefill handoff |
| `handoff-mixed-quant` | `false` | Allow pairing distinct weight quantizations of the same base model on the decode end ([`docs/DISAGG.md`](DISAGG.md)) |
| `rope-scaling` | container | Runtime YaRN override: `yarn:FACTOR[:ORIG]` ([`docs/YARN.md`](YARN.md)) |
| `plugin-options` | none | Plugin settings for this model, over the server-wide ones (see [Plugin options](#plugin-options)) |
| `override-chat-template` | container | Path to a custom `.jinja` chat template |
| `voice-dir` | none | A speech model's voice library: `<name>.wav` clips and a `prompt_text` file of `<name>\|<transcript>` lines (audio.cpp's layout); see "Voice library" below |
| `aligner` | none | A speech model's aligner: the fleet model (one serving `/v1/audio/align`) that times its words when a request sets `timestamp_granularities`; see "Word times" below |
| `chat-template-kwargs` | `{}` | Default template kwargs (e.g. `{"enable_thinking": false}`) |
| `grammar-mask-mib` | `64` | The most host memory one grammar's precomputed token masks may take. A grammar or JSON schema that needs more is refused with a 400 naming this option and its value; several long bounded strings (`maxLength`, `{0,1000}`) on a 262k-piece vocabulary can need over 100. The work one compile may do rises in proportion, and the compiled-grammar cache holds at least four of this size |
| `keep-token` | none | Control tokens chat replies keep as text instead of dropping, e.g. `["<td>", "</td>", "<tr>", "</tr>"]` for Unlimited-OCR's tables (its reference code decodes with `skip_special_tokens=False`) |
| `documents` | `false` | Read PDF and text files sent in a chat message (see "Files" below); needs `rad-pdf`, built with `-DRAD_PDFIUM_DIR` |
| `document-layers` | `both` | What a PDF page becomes: `both` (its picture and its text), `image` or `text`; a model without vision always gets the text |
| `document-text-order` | `layout` | The order of a page's text: `layout` (line by line down the page, each line left to right, far-apart cells split by a tab, columns of prose one after another) or `stream` (as the page draws it). `layout` keeps a table's rows together when the page draws it a column at a time, as pages printed from the web often do; in `stream` order the cells of one row can land lines apart |
| `document-max-pages` / `document-max-mib` | `100` / `50` | Pages a request's files may have together, and the largest decoded file |
| `document-page-tokens` | `1568` | Image tokens a page's picture may cost at `detail: auto` (`low` 512, `high` twice this) |
| `document-timeout` / `document-cache-mib` | `60` / `512` | Seconds to read one PDF; host RAM keeping read files for the next turn (`0` off) |
| `lora` / `max-loras` / `max-lora-rank` | off | Runtime PEFT LoRA adapter slots ([`docs/LORA-ROTATED.md`](LORA-ROTATED.md)) |
| `edit-lora` | none | An image model's edit adapter, `NAME` or `NAME:SCALE` from its `lora` or `lora-dir`: every `/v1/images/edits` request runs with it alone, and one naming adapters of its own is refused. Set it on the model, not under `defaults:` |
| `control-vector` | off | Projective (including weightle.ss GLP v1–v4), additive, or CAST v3 steering vector file(s); up to 2 stacked slots |
| `control-vector-file` | discovery | Exact path to this model's control-vector GGUF, bypassing discovery (sidecar, model dir, `$RADIANCE_HOME/vectors`); implies `control-vector: off`, and a file that does not load refuses startup |
| `weight-sidecar` | none | Sidecar `.rad` overriding selected weights (`rad-sidecar`) |
| `expert-profile` / `expert-pin-top` | none | Pin hottest decode experts resident in VRAM |
| `expert-split` | even | Uneven per-rank expert counts for asymmetric PCIe links; the ranks with the most take the cards with the widest links, whatever order the cards are given in |
| `per-card-budget` | `off` | Under an uneven `expert-split` on cards of different capacity, `on` sizes each card by its own memory; `off` (the default) keeps the smallest card's budget for every rank |
| `temp`, `top-p`, `top-k`, `min-p` | model | Default sampler parameters |
| `reasoning-effort-map` | `{}` | Rewrite requested reasoning-effort names before applying defaults |
| `reasoning-effort-budgets` | `{}` | Per-effective-effort thinking ranges, e.g. `{low: {min-tokens: 64, max-tokens: 1024}}` |
| `debug-graph`, `debug-selection`, `debug-placement` | `false` | Print resolved graph/kernels/placement and exit |
| `autodiagnose` | `false` | Run automated self-verification (greedy determinism, op-repeat, op-oracle vs `libref`, prefix cache) and exit ([`docs/DIAGNOSE.md`](DIAGNOSE.md)) |

**Per-card budget known limits.** `per-card-budget` re-sizes cards only under
`placement: expert_tiered`, the one placement that already re-splits per rank; under
`placement: auto` a per-card world stays on the common (smallest-card) split, because a rank that now fits could pick
`all_vram` while its peer streams. Three limits are accepted rather than hidden:

- The common weights pool charges the expert slab's spare slots (shadow slots, staging ring, tail
  pad) on every rank. On a card whose whole expert plane fits, that reserve is not needed by the
  mover and sits unused inside `vram_weights` (a few hundred MiB); it never blocks an expert from
  fitting, since the same reserve is what the all-resident cap includes.
- `gpu-memory-mib` caps the *smallest* card from above (it becomes a common headroom), so under a
  per-card budget a larger card is sized `its own capacity - that headroom`, not capped at the named
  figure. Use `gpu-headroom-mib` (or a per-card `card-headroom-mib`) for per-card control.
- Only the first card of least capacity gets the suggestion line, so a three-card world with two
  tied smallest cards names one of them. The drafter's own `top_k` is not checked against the split:
  a model whose draft head routes to more experts than the trunk is refused by the block, not here.

Prefix-cache tier staging and the DSpark KV buffers are charged per card by the same arithmetic
and have no known defect under a per-card budget.

### Plugin options

A plugin can declare settings of its own (a kernel library's experimental switch, an architecture's
optional path); they are set in the YAML file and nowhere else, with no flags and no environment
variables. Settings live under `plugin-options:`, keyed by plugin name and then option key, at the
top level (server-wide) and inside a `models:` entry (that model only):

```yaml
plugin-options:                 # server-wide: every model
  exl3i:
    int8-verify: auto

models:
  qwen3.8-27b:
    model: /srv/models/rad/qwen3.8-27b-exl3.rad
    plugin-options:
      exl3i: { int8-verify: "on" }   # this model only; other exl3i options keep the server-wide value
```

Each option resolves to the first of: the model's own value, the server-wide value, the plugin's
declared default (a plugin may declare `auto` as a value and decide what it means). `defaults:` takes
no `plugin-options`; the top-level one is the level every model starts from. A model gets its own
values: two models served by one process may set one plugin differently.

`rad-info --plugins` lists every plugin with its options, their type, allowed values, default and a
line of help. `radiance --config radiance.yaml --check` reads the plugins (without opening them)
and refuses an unknown plugin, an unknown key or a value of the wrong type, naming the file and line
and the closest known name; it then prints each model's resolved options and where each value came
from. The same check runs before the server starts, on `POST /admin/reload`, and when a model's
engine starts. A change to a model's options reloads that model, like any other change to its
keys. A plugin that is installed but declines the machine (a library for another card) is accepted by the
check and its options are ignored with a warning when the engine starts. A file that sets no plugin
option reads no plugin.

---

## 3. Tuning Essentials

The values below are starting points; [`docs/TUNING.md`](TUNING.md) describes how to measure a
per-model change on a running fleet (and the reload/propagation trap that makes a naive A/B
read the wrong config).

- **KV Cache Compression:** `kv-cache-dtype: i8` halves KV VRAM with negligible quality loss; `i6r` and `i4r` (rotated 6-bit/4-bit) compress further for very long contexts. On hybrid models (Qwen3.5/3.8, GLM, Nemotron), lowering `max-num-seqs` (e.g., `8` instead of `32`) frees substantial VRAM held by per-sequence recurrent state.
- **Large MoE Models (`placement: expert_tiered`):** Routed experts spill into `host-pool-mib` (pinned RAM) and hot experts migrate into VRAM dynamically. Note that the `amdgpu` driver limits total pinned memory to roughly `RAM - RAM/64 - 1.5 GiB`. Use `expert-profile` + `expert-pin-top` to keep decode-hot experts resident.
- **Long Context & Prefix Caching:** Full-attention blocks are content-hashed for prefix reuse; linear-attention states are checkpointed every `checkpoint-interval` tokens. The auto `checkpoint-slots` count pins host memory for those states; if it is large (e.g. 320 slots, 19.8 GiB on Qwen4-35B-A3B at tp 2) KFD can keep evicting the process's GPU queues and decode steps stall for tens of seconds, so cap it there. A small count such as `checkpoint-slots: 32` (1.97 GiB on Qwen4-35B-A3B at tp 1) is the better default: at `0` the linear-attention layers have nothing to resume from, so a repeated prefix is prefilled in full (a 29K-token prefix took 3.4 s to first token at 0 versus 0.07 s at 32 on one R9700). Use `0` only if pinned memory itself causes stalls. For contexts exceeding VRAM KV capacity, configure `kv-resident` / `kv-host-tokens` ([`docs/KV-STREAMING.md`](KV-STREAMING.md)).
- **Many Long Sessions:** Admission is throughput-first by default: within a request priority it takes the request with the least prefill left after its prefix-cache hit, so cached sessions keep decoding instead of being evicted by cold ones. `sched-max-wait-ms` (default `120000`) bounds any request's wait; keep it below client timeouts. Pair it with `scheduler.swap-hold` on a fleet that switches models.
- **Prefill Chunking:** `max-num-batched-tokens` caps tokens per step. Larger chunks (`2048`–`4096`) amortize host-tiered expert transfers during prefill; smaller chunks reduce inter-token latency for concurrent decode streams. On a model with linear-attention state a chunk stops at the next `checkpoint-interval` (`2048`), so a larger budget alone does not lengthen it: set `prefill-span` too, as [`deploy/compose/tp1.radiance.yaml`](../deploy/compose/tp1.radiance.yaml) does for NemoChonk-Nano. The `chunk geometry` line at startup prints the chunk length in effect.
  Example: NemoChonk-Nano-95B-A7B-Preview (IQ8R) on one R9700 with a 64 GiB host pool, one request at a time. `max-num-batched-tokens: 8192`, `prefill-span: 4` and `prefill-span-min: 0` took a 31K-token source-code prompt from about 1,000 to 3,300 tok/s and a 4K-token one from about 1,000 to 1,800; the budget alone gave 1,150 and 1,040. The cost: 2.8 GiB less VRAM for weights, decode after the prompt 5 to 10% slower, and a prefix hit that resumes every 8192 tokens instead of every 2048. A step shared with decoding requests keeps the 2048-token chunk.
  At TP3 on 3× V620 (`gfx1030`), `max-num-batched-tokens: 6144`, `prefill-span: 3`, `checkpoint-interval: 2048` and `gpu-headroom-mib: 256` measured +2.9–4.2% prefill at 16K–128K; see the three-rank prefill notes in [`docs/TP3.md`](TP3.md) for the table, `wht6`/`prefill-span-min` findings, and the 8192 sizing-declare caveat.
- **Disaggregated Prefill:** With spare cards, run two engines of the same container inside one fleet — one computing prompts (`handoff-pool-mib`) and one decoding (`prefill-model`), both with `prefix-cache-mib` set — to isolate decode latency from concurrent long-prompt prefills. Set `flex: {kv: {min-tokens: N}}` on both models to pre-back KV capacity and avoid on-demand growth during handoff ([`docs/DISAGG.md`](DISAGG.md)).
- **Speculative Decoding:** Containers with bundled DFlash2, MTP, DSpark or LiliCorr drafters activate automatically (`num-speculative-tokens: auto`). Set `num-speculative-tokens: 0` to disable, or `draft-window: adaptive` for workloads with variable acceptance rates. With a block drafter, `draft-depth: adaptive` cuts the verify chain when the head's top probabilities fall off; on Qwen4-35B-A3B-IQ8R (DFlash2, TP3) it measured +29% decode and acceptance 0.14 -> 0.50 (see the IQ8R serving notes in [`docs/QWEN4-35B.md`](QWEN4-35B.md)). To measure a per-model change on a running fleet, see [`docs/TUNING.md`](TUNING.md).
- **Multi-Card TP:** `tp: 2`, `3`, `4` and `8` are supported (see [`docs/TP3.md`](TP3.md) for arbitrary world sizes). `tp-wire: wht6` reduces all-reduce traffic on PCIe links.
- **Runtime LoRAs & Control Vectors:** Load LoRAs via `lora:` in YAML or `POST /v1/load_lora_adapter`, then address them as `"model": "<base>:<adapter>"`. Adapters bind to plain fp GEMMs and to the rotated int8 / IQR GEMMs (`i8a8h`, `w4a8i8_asym`) of text models and generators alike, applied in the rotated basis with no copy of the weight; see [`docs/LORA-ROTATED.md`](LORA-ROTATED.md). Control vectors support live updates via `/admin/control-vectors`, as well as **weightle.ss GLP (GGUF Layer Projection) v1–v4** vectors (`--control-vector on --control-vector-file <glp.gguf>`), with fail-closed validation of `glp.mode`, `glp.spec_version` (1..4), `glp.content_sha256` (grouped `sha256(directions || probes)`), `glp.probe_sha256`, `glp.alpha_default`, rank-$k$ subspaces (`glp.rank`, `glp.orthonormal`, `glp.dir_scales`, `glp.layer_scales`), v3 `glp.hook_point = hc_fold_pre_engram` with paired attention-writer arming and mean-stream broadcast (`residual_stream_post_layer` on single-stream / gated-HC models), and v4 `glp.clamp` (`none`, `relu`, `glp.orientation_margin`, `glp.clamp_tau`, `glp.layer_taus`), `glp.stream_convention` (`single`, `mean`, `per_stream`, `concat`), and oblique `probe.*` + `glp.layer_biases` (`W V^T = I` checked to `1e-3`; accelerated on `gfx1030` via `libgfx1030`'s `hc_glp` kernel). `control-vector-file` names one model's exact GGUF instead of automatic discovery (sidecar, model dir, `$RADIANCE_HOME/vectors/`, and the persistent Hugging Face cache `<download-dir>/StillDeadcode/radiance-vectors`, fetched on demand via `scripts/hfget.sh`). Discovery keys vectors by the model's structural identity (`<arch>-<n_embd>-<n_layers>-control-vector.gguf`, with an optional model-name prefix) read from the container header.

---

## 4. HTTP & WebSocket API

### Endpoints Overview

| Category | Endpoints |
|---|---|
| **Chat & Completions** | `POST /v1/chat/completions` (+ `/input_tokens`), `POST /v1/completions`, `POST /v1/responses` (+ `/input_tokens`), `GET /v1/models`, `GET /v1/models/*id` |
| **Anthropic Messages** | `POST /v1/messages`, `POST /v1/messages/count_tokens` |
| **llama-server Compat** | `POST /completion`, `POST /completions`, `POST /infill`, `POST /apply-template`, `GET /props` |
| **Embeddings, Rerank & Classify** | `POST /v1/embeddings`, `POST /v1/rerank` (also ModernBERT cross-encoders, declared at convert with `rad-convert --set retrieval.type=rerank`), `POST /v1/classify` (sequence classifiers; vLLM's request and response) |
| **Decision Models** | `POST /v1/systemone`, `POST /v1/decisions` (served only when the container declares one: convert with `rad-convert --set decision.type=d1\|clef\|mica\|readout\|hsdecide`; `rad-convert` sets `laya` for a Laya checkpoint directory, and `hsdecide` reads the release's `decision.json` beside the checkpoint) |
| **Images** | `POST /v1/images/generations`, `POST /v1/images/edits` |
| **Audio (TTS, ASR, Live)** | `POST /v1/audio/speech`, `GET /v1/audio/voices`, `WS /v1/audio/speech/stream`, `POST /v1/audio/transcriptions`, `POST /v1/audio/align`, `WS /v1/realtime` |
| **Video** | `POST /v1/videos`, `GET /v1/videos`, `GET /v1/videos/:id`, `DELETE /v1/videos/:id`, `GET /v1/videos/:id/content` |
| **3D Shapes** | `POST /generate`, `POST /send`, `GET /status/:uid` |
| **Tokenizer & LoRA** | `POST /tokenize`, `POST /detokenize`, `GET /get_tokenizer_info`, `GET /v1/loras`, `POST /v1/load_lora_adapter`, `POST /v1/unload_lora_adapter`, `POST /v1/loras/validate` |
| **Health & Metrics** | `GET /health`, `GET\|POST /ping`, `GET /load`, `GET /version`, `GET /server_info`, `GET /metrics` (Prometheus), `GET /` (`/dashboard`), `GET /stats`, `GET /graph`, `GET /sessions`, `GET /history` |
| **Admin & Fleet** | `GET /diagnostics`, `POST /reset_prefix_cache`, `POST /admin/prefix-cache/save`, `POST /admin/max-in-flight`, `GET\|POST /admin/control-vector[s]`, `DELETE /sessions[/:label]`, `GET /admin/fleet`, `POST /admin/reload`, `POST /admin/reload/check`, `POST /admin/models/:name/:action` |

*(Chat, embeddings, images, models, rerank, audio and responses routes are also available without the `/v1` prefix.)*

*Decision models answer by the container's `decision.type` (d1, clef, laya, mica, readout, decider); the readout models (GLiDE, Meteor, Adjudex, pplx-decider, d3) are converted with `--arch readout --set decision.type=readout`, see [ARCHITECTURES.md](ARCHITECTURES.md#decision-readout-templates); roudone Decider-4B with `--arch decider --set decision.type=decider` ([ARCHITECTURES.md](ARCHITECTURES.md#decider-jev-pointer-head)).*

### Quick Examples

The examples assume a server without a key. With `api-key` or `api-key-env` set, add `-H "Authorization: Bearer $RADIANCE_API_KEY"` to each.

**Chat with thinking toggle and tool calls:**
```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen3.8-27b",
  "messages": [{"role": "user", "content": "Explain ReBAR in two sentences."}],
  "chat_template_kwargs": {"enable_thinking": false},
  "max_tokens": 128
}'
```

Some models cannot turn thinking off. If the chat template ignores `enable_thinking` and has no level for "off" (Muse Glimmer), every request to turn it off is sent as the template's lowest `reasoning_effort`. The startup log line `chat: the template takes reasoning_effort ...` says what `none` and `minimal` do on the loaded model.

**Reasoning effort bounds:**
```yaml
models:
  qwen:
    model: /models/qwen.rad
    reasoning-effort-map: {minimal: low}
    reasoning-effort-budgets:
      low: {min-tokens: 64, max-tokens: 1024}
      high: {min-tokens: 512, max-tokens: 8192}
```

The effort map is applied first, then the matching range becomes the request default. A request may
override either bound with `"reasoning":{"min_tokens":128,"max_tokens":2048}`. The existing
`thinking_token_budget`, `thinking_budget` and `reasoning_budget` request fields remain maximum-only
aliases. `max_tokens: -1` means no thinking maximum. Radiance refuses a positive minimum when the
request's total output allowance cannot also hold the reasoning close and an answer token.

**Multimodal input** (images/video/audio must be `data:` URLs — remote URLs are refused to prevent SSRF):
```json
{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
  {"type": "text", "text": "Describe this image."}
]}
```

**Files** (with `documents: true`): a PDF or a text file, inline as base64 or a `data:` URL, in OpenAI's `file` part, the Responses API's `input_file` or Anthropic's `document` block (`base64`, `text` and `content` sources; `file_id`, URLs and citations are refused):
```json
{"role": "user", "content": [
  {"type": "file", "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,..."}},
  {"type": "text", "text": "Summarise the second section."}
]}
```
Each page becomes a header (`--- report.pdf, page 3 of 12 ---`), a picture of the page for a model that takes images, and the page's text, as the hosted APIs give a PDF to their models. The picture is drawn to a token budget (`document-page-tokens`; a part's `detail: "low"|"high"` changes it), not at a resolution. The PDF is read by `rad-pdf` (pdfium) in a process of its own with memory, CPU and time limits, so a broken or hostile file fails its own request only. Pages render deterministically and the prefix cache keys a picture by its pixels, so a conversation that sends the same file every turn reuses its prefix; the read itself is cached by content (`document-cache-mib`). A text file (by its type or name, valid UTF-8) becomes one text part under its name. Scanned pages have no text layer: the picture carries them. Fonts a PDF does not embed are drawn with pdfium's built-in fallbacks, so a CJK document without embedded fonts may draw poorly while its text still reads. A chat model that reads files states `documents: true` on its card.

**Image generation:**
```sh
curl -s localhost:8000/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image","prompt":"a lighthouse at sunset","size":"1024x1024"}' \
  | python3 -c 'import sys,json,base64; open("out.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

A model that declares samplers also takes `"sampler"` and `"scheduler"` on a generation request,
by ComfyUI's names: `euler`, `euler_ancestral` (which `euler_a` is also accepted as) and `er_sde`,
with the sigma schedules `simple` and `beta` (and the model's own, which MOSS-Image and
Qwen-Image 2.1 name `normal` and serve by default). A model that declares none answers either field
with an error, and so does one that does not serve the name asked for -- the sampler's error lists
what it does serve.

A flow-matching model whose schedule is shifted also takes `"shift_terminal"`, in `[0, 1)`, in
place of its own terminal stretch (diffusers' `shift_terminal`; 0 for none): Qwen-Image 2.1
stretches its schedule to end at 0.02, and its Lightning adapter is distilled without that, so a
request running the adapter sends 0. A model on a fixed or trained schedule refuses it.

**Video generation (async job):**
```sh
ID=$(curl -s localhost:8000/v1/videos -H 'Content-Type: application/json' \
  -d '{"model":"minimax-h3","prompt":"waves on a rocky coast","seconds":5,"size":"1344x768"}' | jq -r .id)
curl -s localhost:8000/v1/videos/$ID
curl -s localhost:8000/v1/videos/$ID/content -o out.mp4
```

A video request may name a `"sampler"` its card lists in `video_samplers`: MiniMax-H3 serves `euler`,
`res_multistep`, `lcm`, `dpmpp_2m` (the step `res_multistep` takes here too) and `er_sde`. Where the
card lists `video_schedulers` it may also name a `"scheduler"`: `normal` (the model's own), or
ComfyUI's `simple`, `beta` and `beta_57` (alpha 0.5, beta 0.7), each at the video's `shift` and the
soundtrack's `audio_shift`. `num_inference_steps` counts H3's sigma grid points, so an 8-step ComfyUI
workflow is 9 here. A distilled release with a trained schedule serves `normal` alone.

**Image upscaling:** an image filter (ESRGAN, RealPLKSR, DAT, Kandinsky ImageSR) or a restoration
model answers `/v1/images/edits` with the picture upscaled by `scale`, resized to `outscale` or
`size` (WIDTHxHEIGHT at the picture's aspect) when given. Without `scale`, a target runs the
smallest scale that reaches it. Requests wait for the one before them.
A restoration model that restores clips takes an MP4 or MOV as `input_reference` on `/v1/videos`,
with `scale` or `size`, as a video job; a clip larger than the model's tile runs in overlapping
tiles, up to `upscale_max_clip_side` a side. The clip, up to `upscale_max_frames` frames, is read,
restored and encoded a window at a time; a streaming model (FlashVSR+) keeps a tiled clip's frames in
a temporary file in `TMPDIR`, 3 bytes an upscaled pixel. On a picture or a clip `strength`, 0 to 1
(the default), is the restored pixels' share over the resized source's: 0.65 blends 35% of the source
back in, which softens over-sharpened skin. Its card states `image_upscale`, `upscale_strength`, and
`video_upscale` when it restores clips.
```sh
curl -s localhost:8000/v1/images/edits -F model=imagesr -F image=@in.png -F scale=2 \
  | python3 -c 'import sys,json,base64; open("out.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

**Subject masks:** a mask model (U^2-Net, IS-Net or BEN2) answers `/v1/images/mask` with a grey PNG of the
picture's size, white where its subject is; `background=transparent` returns the picture with the
mask as its alpha instead. The picture is sent as for an edit; `output_format` is png (default) or
webp, and jpeg for a plain mask. Its card states `image_mask`.
```sh
curl -s localhost:8000/v1/images/mask -F model=u2netp -F image=@in.png -F background=transparent \
  | python3 -c 'import sys,json,base64; open("out.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```
BEN2 keeps hair and fine edges the other two lose. Convert `model.safetensors` of
https://huggingface.co/PramaLLC/BEN2 (MIT):
```sh
rad-convert model.safetensors --recipe data/recipes/ben2-bf16.recipe -o ben2.rad
```

**Speech / Music (`/v1/audio/speech`) & ASR (`/v1/audio/transcriptions`):**
```sh
curl -s localhost:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"breeze-tts2","input":"Hello from Radiance."}' -o speech.wav

curl -s localhost:8000/v1/audio/transcriptions \
  -F model=qwen3-asr -F file=@speech.wav

# Word timestamps, on a model whose encoder times them (Cohere Transcribe 2)
curl -s localhost:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2 -F file=@speech.wav -F 'timestamp_granularities[]=word' \
  -F response_format=verbose_json | jq '.words[:3]'
```

A model that reads a passage best a few clauses at a time (Ming-3.0-TTS) declares a piece size: a
longer `input` is cut at its clauses into pieces of at most that many words (a CJK character counts
as one), each generated in turn and returned or streamed as one response; a voice described by
`instructions` is held across the pieces. `"split_granularity"` overrides the cut per request:
`"none"` keeps the input whole, `"sentence"` or `"clause"` picks where it may be cut.

An audio model's card states what a request may carry: `audio_kind` (`"speech"`, or `"music"`
whose `input` is the lyrics), `audio_max_seconds` (the longest `duration`, a piece's on a model
that cuts its input; without one the model ends the audio itself), `audio_instructions` and
`audio_instructions_required`, `audio_voice` (a `voice` names one of the model's own),
`audio_voices` (the model's own voices it declares, `[]` when it lists none), `audio_voice_free`
(it takes names beyond that list: Ming-3.0-TTS voices any built-in `ip` name, such as `US_Emma`),
`audio_voice_library` (`GET /v1/audio/voices` lists voices for it), `audio_max_references` and
`audio_response_formats`.

**Voice library:** a model that clones a voice can serve one from `voice-dir`. The layout is
audio.cpp's, so one folder serves both:

```
voices/
  narrator.wav            # the clip
  prompt_text             # one line per clip: narrator|What the clip says, word for word.
```

A request's `"voice": "narrator"` then clones `narrator.wav` with its transcript, exactly as
sending them in `references` would. Instructions still direct it on a model that takes both. A
request's own `references` win, and a name the library doesn't hold is the model's own voice
(a library name shadows a built-in voice of the same name). `GET /v1/audio/voices` lists the
library's voices that have both a clip and a transcript, as `{"voices": [...]}`, and the
model's built-in voices apart, as `"builtin": [...]` (its card's `audio_voices`). A model whose
voices are open-ended (`audio_voice_free`) lists none there; their names are in its
documentation. On a multi-model server, `?model=` picks the model. There is no default folder.

**Word times (`/v1/audio/align`):** a forced aligner (Qwen3-ForcedAligner-0.6B) answers where each
word of a known transcript is spoken. It takes the recording and its text as a form, and an
optional `language`:

```sh
curl -s localhost:8000/v1/audio/align -F model=aligner -F file=@speech.wav \
  -F text='For just now he was not allowed to speak out loud'
# {"task":"align","language":"","duration":3.2,"text":"For just now he was not allowed ...",
#  "words":[{"word":"For","start":0.0,"end":0.16},{"word":"just","start":0.16,"end":0.48}, ...],
#  "usage":{"type":"tokens","input_tokens":78,"output_tokens":0,"total_tokens":78}}
```

The words are the transcript's letters and numbers: punctuation is dropped, each CJK character is a
word of its own, and Japanese and Korean, which need a morphological analyser, are refused. A clip
is timed in one pass of up to 300 s; the aligner's plugin option `align-seconds` (`qwen3asr_bf16`, 30 to
300) lowers that bound, and its audio encoder's memory with it, without changing any time:

```yaml
models:
  aligner:
    model: /srv/models/Qwen3-ForcedAligner-0.6B-hf
    preload: false               # loaded on the first request that needs it
    ttl: 300                     # and unloaded once idle (park: unload), if wanted
    park: unload
    plugin-options:
      qwen3asr_bf16: { align-seconds: 60 }
  ming3-tts:
    model: /srv/models/ming3-tts-bf16.rad
    aligner: aligner             # this model's requests may ask for word times
```

A speech model whose entry names an `aligner` answers `"timestamp_granularities": ["word"]` on
`/v1/audio/speech` with each word's time in the audio it made: each piece is aligned with its own
text once it is generated, its times placed after the audio of the pieces before it. The response
is then JSON, `{"audio": <base64 in response_format>, "response_format", "sample_rate",
"channels", "words": [{"word", "start", "end"}]}`; streamed as events, each piece's words follow its
audio as a `speech.audio.words` event (`{"piece": i, "words": [...]}`) before `speech.audio.done`.
Without the field nothing is aligned and the aligner is never loaded. The field is refused on a
model whose entry names no aligner (a music model, or a single-model server: align the audio with
`/v1/audio/align` instead) and with `stream_format: "audio"`, whose bytes cannot carry the words.
The aligner must fit on the cards beside the speech model, or wait for room as any request does.

**Live concurrency tuning:**
```sh
# Global cap (0 = unlimited)
curl -s -X POST localhost:8000/admin/max-in-flight -H 'Content-Type: application/json' -d '{"max_in_flight": 4}'
# Per-model fleet cap
curl -s -X POST localhost:8000/admin/models/qwen3.8-27b/max-in-flight -H 'Content-Type: application/json' -d '{"max_in_flight": 2}'
```

---

## 5. Operations, Security & Troubleshooting

- **Dashboard & Monitoring:** Open `http://localhost:8000/` for live VRAM, throughput, draft acceptance, queue depth and fleet state. Scrape `/metrics` with Prometheus (a Grafana dashboard is in `deploy/grafana/`). Request log lines (`req <id> done ...`, the request's admitted line, and `req refused ...`) carry an optional ` trace=<32-hex-id>` field right after ` from <peer>` when the request has a valid W3C Trace Context `traceparent` header; an absent or invalid header leaves the line unchanged.
- **Security:** Set `server.api-key-env` before exposing the server beyond localhost. Admin routes (`/diagnostics`, `/admin/*`, LoRA load/unload, session delete) require loopback or an authenticated API key. `server.DO_NOT_USE_UNLESS_YOU_KNOW_WHAT_YOU_ARE_DOING_enable_remote_dashboard_access_without_apikey: true` lifts the loopback requirement for read-only dashboard and status routes (`GET`/`HEAD`) on a trusted LAN only — mutating admin routes (`POST`/`DELETE`) still require loopback or an API key, and foreign-`Origin` requests are refused; it must never face the internet.
- **Environment Variables:**
  - `RADIANCE_HOME`: colon-separated plugin search directories.
  - `RADIANCE_KERNELS`: comma/colon-separated kernel library precedence (overridden by `server.kernels`).
  - `RADIANCE_API_KEY` (or whatever `server.api-key-env` names): server auth token.
  - `RADIANCE_REL_COMPACT_MIN`: minimum sequence length for Inkling 2 relative-attention compaction.
  - `R4D_ATTN_GQ_CHAIN`: `1` enables chained launches for gated decode attention at Flash-Next's four-rank geometry (`attn_decode_gq_`/`ghq_h256_gqa6_bs4_*`) and for its two-rank sparse int8 form (`attn_decode_ghq_h256_gqa12_i8`, at decode heights); byte-identical to plain launches (read once per process; unset uses plain launches).
  - `RADIANCE_DS41_VISION_MIB` limits the RAM used for DeepSeek V4.1 image reuse per loaded engine. The default is 256 MiB when CMake finds OpenSSL Crypto. Set 0 to disable it or 1–1024 to select a budget in MiB. Without Crypto the server encodes images normally. This feature works independently of tensor parallelism.
    - The server retains transformed image patches and encoder results in process memory. It checks the complete patch data and layout before a hit. Up to 128 images can be retained. Entries expire after 30 minutes without use and are removed on lookup or engine teardown. No image cache is written to disk.
    - Reuse is scoped to the HTTP client and model. For reuse across reconnects, send a stable session ID (for example, `X-Session-Id`) or retain a matching tool call and result with a long call ID. Otherwise reuse is confined to one connection. Adapters, control vectors and encoder dumps bypass this cache.
    - In a chat carrying media, a literal `<__media__>` in message text is shown to the model as `< __media__>`. Real image blocks keep their original positions. Text-only chats keep the literal. For DeepSeek templates that reject a quoted `<｜deepseek_image｜>`, the server writes its opening bracket as the literal characters `\u003c`. Use an image content block to send an actual picture.
  - `RADIANCE_DS41_CHAIN`: DeepSeek V4.1's decode rows that only it issues (the GGML-coded embedding, a layer's elementwise and mHC rows, the sparse attention and the indexer's candidates) and the three-rank one-shot all-reduce always run as chained launches; `1` chains the rows it shares with other plugins too (the GGML-coded linears, lm_head, routed experts up to 4 tokens, small-form `moe_scatter`, `swiglu_clamped`, `mhc_contract`, the scored router, the indexer's score and top-k); byte-identical to plain launches (read once per process).
  - `RADIANCE_DS41_PF_SMALL`: DeepSeek V4.1 prefill runs `mhc_mix`, the f32 `gemm_nt` and `rope_rows_roundtrip` as tiled kernels at 64 or more rows (byte-identical to the old kernels); on by default, `0` keeps the old kernels (read on every launch).
  - `RADIANCE_R4D_CHAIN_SKIP`: comma-separated libr4d row names kept plain for one run, to measure a row's chained form against its plain one without a rebuild.
  - `RADIANCE_AQL_CHAIN=0`: disable chained launches at the AQL stream layer while keeping kernel arguments in VRAM.
  - `RADIANCE_AQL_CHAIN_FENCE=1`: keep the packet processor's acquire fence on every chained launch (for isolating unfenced launch races).
  - `RADIANCE_AQL_HOST_KARGS=1`: keep kernel arguments in pinned host memory even with a large BAR, to reproduce a small-BAR card.
  - `RADIANCE_AQL_HOST_CHAIN=1`: let chained launches run where kernel arguments are in host memory (they are off by default there; the chain counter lives in that memory).
  - `RADIANCE_CPU_TAIL=1`: under `expert_tiered`, decode computes the int8 rotated experts that sit in the host pool on the CPU (AVX-512 VNNI, AVX-VNNI or plain AVX2) instead of reading them over the link. Off by default; see `docs/CPU-TAIL.md`.
  - `RADIANCE_HC_QUANT_E4M3=1`: opt-in load-time BF16-to-E4M3 quantisation for hyper-connection `hc_read` weights.
  - `RADIANCE_HC_WRITE_READ=0`: disable the fused `hc_write_read` hyper-connection op in `qwen4exp_fp8` (enabled by default).
  - `HF_TOKEN`: Hugging Face token used by `scripts/hfget.sh` for gated repos.
- **Troubleshooting:**
  - *Unresolved ops at startup:* Check `RADIANCE_HOME`, run `rad-info --plugins`, and verify your GPU target matches a built kernel library (`libr4d` for `gfx12`, `libhalo`/`libr3d` for `gfx11`, `libv20` for `gfx906`, `libcdna` for `gfx908`, with `libgeneric` behind them).
  - *OOM / host pin failure:* Check the startup memory ledger, lower `max-num-seqs`, `max-model-len`, `host-pool-mib` or `prefix-cache-mib`, or switch `kv-cache-dtype` to `i8`/`i6r`/`i4r`.
  - *Refused legacy container:* Block-FP8, MXFP4 trunk, M2XFP4 and ParoQuant 1.x containers are refused by name; use IQ8R, IQR-V4, EXL3-V3, BF16 or GGUF containers.
  - *Self-measurement:* Set `diagnose: /tmp/diag` under a model entry to run the built-in benchmark/parity suite ([`docs/DIAGNOSE.md`](DIAGNOSE.md)).
