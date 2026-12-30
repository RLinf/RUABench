> [Docs Home](../README.md) · [Simulation](README.md) · [Online Version ↗](https://ruabench.github.io/docs/parallel-environments.html) · [Chinese](../../zh/simulation/parallel-environments.md)

# Parallel Environments

To test multiple environments on one GPU, run one simulation process per terminal. Use the same timing tier and a separate output directory for each process. Official evaluations use one environment per GPU by default.

<a id="parallel-launch"></a>
## Evaluate a task in one scene

[Download the reference layouts](../usage/installation.md#download-reference-layouts) and start the local π₀.₅ server. Set `PI05_CHECKPOINT_ID` to the ID of the checkpoint loaded by the server, then run this command from the repository root.

```bash
ruabench eval vla pi05 --suite ./layouts \
  --tasks pick_parcel_single --scene warehouse \
  --speeds realtime --checkpoint "$PI05_CHECKPOINT_ID" \
  --output runs/pick_parcel
```

This command evaluates all five `pick_parcel_single` reference layouts in the `warehouse` scene one at a time and saves the results to `runs/pick_parcel`.

<a id="parallel-prewarm"></a>
## First-run and parallel prewarm

On a fresh machine, run one episode on its own first so Isaac Sim can compile its shaders.

### Prewarm and configure separate caches

1. **Run one short single-worker warmup** in the target mode (such as `realtime`) into a seed cache directory; if the task uses cuRobo, also pass `--planner-cache` to warm planner kernels.
2. **Clone one writable copy per worker** (`kit_0`, `kit_1`, …) and set `RUABENCH_KIT_CACHE` in each terminal. Run `export RUABENCH_KIT_CACHE=~/.cache/ruabench/kit_0` in the first and `export RUABENCH_KIT_CACHE=~/.cache/ruabench/kit_1` in the second. **Never share one writable Kit cache directory across concurrent workers.**

```bash
# 1) Warm shader caches with a short single-worker run (no spaces in cache paths)
RUABENCH_KIT_CACHE=~/.cache/ruabench/kit_seed \
python -m ruabench run --task pick_parcel_single --mode realtime \
  --steps 5 --gpu-id 0 --output /tmp/ruabench_prewarm

# 2) Clone an isolated cache copy per worker (example for 2 workers)
cp -a ~/.cache/ruabench/kit_seed/. ~/.cache/ruabench/kit_0
cp -a ~/.cache/ruabench/kit_seed/. ~/.cache/ruabench/kit_1
```

**Optional read-only snapshot**: if you prefer not to copy directories manually and leave `RUABENCH_KIT_CACHE` unset, you can set `cache_snapshot: /path/to/warmed_renderer_cache` (for example `renderer/runtime/cache` from a warmed run or `kit_seed/renderer`) in a custom rendering YAML passed via `--rendering-config`. Each run clones the snapshot into its own runtime directory without modifying the source.

### Suite options and environment variables

| Option / Env var | Default | Description |
| --- | --- | --- |
| `--suite` | Required | Layout directory containing `version.json`. |
| `--gpu` | `0` | GPU used for rendering. |
| `RUABENCH_KIT_CACHE` | Unset | Use a separate Kit cache directory for each process. |
| `--planner-cache` | per run | ASCII directory for cuRobo/Warp kernel caches; warm once and reuse across runs |
| `--cpu-threads` | `4` | CPU thread limit per process. |
| `RUABENCH_TEXTURE_CACHE` | temp dir | Texture cache path (no spaces); point it at a fast local SSD or `/dev/shm` |
| `RUABENCH_BUFFER_DIR` | `/dev/shm` | Frame-ring directory; redirect to a fast local disk when `/dev/shm` has less than 8 GiB free |

<a id="parallel-environment-count"></a>
## Concurrency and hardware guidelines

| Hardware / workload | Suggested workers | Notes |
| --- | --- | --- |
| RTX 4090 (24 GB) | 1–2 / GPU | Start at 1–2 workers for heavy single-arm or dual-arm tasks to keep VRAM and camera frames within budget. |
| RTX 4090 (48 GB) | Up to 4 / GPU | Single-arm and most dual-arm tasks sustain 4 workers when given isolated prewarmed caches and enough physical CPU cores. |
| Dual-arm dexterous + cuRobo | Fewer workers or split GPUs | cuRobo competes with camera rendering on one GPU; use `--device-config` to place `model` on a separate GPU (see [device splitting](../usage/configuration.md#offline-and-realtime-settings)). |

- **CPU pinning and governor**: pin each worker with `taskset` to disjoint physical cores inside **one NUMA node** (4 cores for light tasks, 8–12+ cores for heavy physics tasks), and keep the Linux CPU governor set to `performance` to avoid `powersave` throttling or container CPU caps.
- **Scale up gradually**: confirm a clean single-worker run before scaling to 2 or 4 workers. If episodes return `infra_invalid` (`realtime_clock_overrun` or `realtime_image_timeout`), check CPU cores/frequency, cache prewarm and rendering presets, then lower the worker count.

---

← Previous: [Domain Randomization](domain-randomization.md) &nbsp;|&nbsp; Next: [Target Selection Tasks](tasks/target-selection.md) →
