# nuPlan planner runtime benchmark

This timing-only package leaves the existing Drift, Flow, Diffusion, and PLUTO planner code untouched.

Protocol:

- one Quadro RTX 6000 (`CUDA_VISIBLE_DEVICES=0`), batch size 1;
- the same selected Val14 reactive scenarios for every planner;
- sequential execution, rendering/refinement/metrics disabled;
- 10 warm-up planning ticks per scenario, followed by 80 measured ticks;
- validation is performed per scenario, so the scenario-token list can be changed
  without editing the runner or its expected total count;
- CUDA synchronization before and after both the model forward and complete planner call;
- raw per-tick JSONL plus aggregate/per-scenario CSV, JSON, and Markdown summaries.

The requested checkpoints have different native generation settings and those settings are preserved:

| Planner | Native trajectory points | Native generator setting |
|---|---:|---:|
| Drift Planner | 40 | one forward pass |
| Flow Planner | 80 | 4 midpoint ODE steps (actual NFE is measured) |
| Diffusion Planner | 80 | 10 DPM-Solver steps (actual NFE is measured) |
| PLUTO | 80 | one model forward pass |

Changing these values would no longer benchmark the supplied trained configurations. The output table therefore reports horizon, solver steps, and measured network function evaluations next to latency.

The supplied Flow checkpoint stores a 10-feature `ego_current` normalization schema,
while the current online `DataProcessor` emits 16 features by appending vehicle
size/type fields. The timing wrapper trims only those six appended fields before
normalization so that online inference matches the checkpoint schema; the original
Flow source remains unchanged.

Run on the remote host:

```bash
cd /home/syk/workspace/Planner
bash runtime_benchmark/run_benchmark.sh
```

Optionally pass a result base directory and fixed run ID:

```bash
bash runtime_benchmark/run_benchmark.sh /home/syk/workspace/Planner/runtime_benchmark/results paper_runtime_v1
```

The optional third argument is a comma-separated planner selection. For example,
run only PLUTO with the same protocol:

```bash
bash runtime_benchmark/run_benchmark.sh \
  /home/syk/workspace/Planner/runtime_benchmark/results \
  pluto_runtime_v1 \
  pluto
```

Each timestamped result directory contains `summary.md`, `summary.csv`, `summary.json`, raw JSONL, console logs, nuPlan outputs, and GPU state snapshots.
