# Record 004 — InstantTrack v1.4 speedrun (`FULL_COLLISION`, `seed=0`)

- **Algorithm**: `InstantTrack-v1.4-speedrun-FULL_COLLISION`: record 003's algorithm and hyperparameters, unchanged (`PRESET[instanttrack]` of `Huy-Quang-Dao/InstantTrack` `v1.4.0` @ `b9512a96d4e82e6ddea9a6de3b03276888bbcb2c`), plus three systems flags from [`instanttrack_speedrun.patch`](instanttrack_speedrun.patch) (`PRESET[speedrun]`)
- **Trainer / Simulator**: PyTorch + `mjlab` / MuJoCo Warp (world-model BPTT + Muon + CUDA graphs, InstantTrack v1.4)
- **Hardware**: `1 × NVIDIA RTX PRO 6000 Blackwell Server Edition` (`sm_120`, 96 GB, driver `580.82.07`), Colab G4, AMD EPYC 9B45 (48 vCPUs), 176 GB RAM
- **Runtime**: training `torch 2.9.0+cu128` (InstantTrack's `uv` lock), `mjlab 1.6.0`, `mujoco 3.11.0`, `mujoco-warp 3.11.0`, `warp-lang 1.16.0`; referee as pinned by this repository
- **Seed**: `0`
- **Training commit**: `be5f8e12c4ff8122922dc23902ec5dff0903f7a0` (InstantTrack `b9512a96` + the 3 commits of the patch; `git am` reproduces the hashes)
- **V2 physics & data**: G1 constants patched with [`patch_full_collision.py`](../../../baselines/instanttrack/vm/patch_full_collision.py) to the frozen [`assets/g1/g1.xml`](../../../assets/g1/g1.xml) (`FULL_COLLISION`, `njmax=1024`, `nconmax=256`) and the pinned 40 LAFAN1 CSVs, as in record 003

## What changed

Only how the clock is spent; every training update is one record 003 would make.

| Flag | Change | Effect on the clock |
| --- | --- | --- |
| `--precompile` | Runs each update function once (forward and backward; optimizer steps and EMA disabled; every parameter, buffer and the random state restored) and captures the evaluation-sweep CUDA graph **before** `t_start`; the update graphs are then captured after one eager update instead of three | One-time `torch.compile` / CUDA-graph work, which rule 3 excludes, leaves the clock. Record 003 counted `201.07 s` of it in iteration 1 and ~`15 s` more at its first evaluation sweep (iteration 1,000). Here the first iteration ends `0.4 s` after `t_start` |
| `--eprobe_lean` | The evaluation sweep's step computes physics, termination and the evaluation flags only (no reward, forward kinematics, transition record or return bookkeeping, none of which the sweep reads) | Same failures, fewer kernels on the sweep's side stream |
| `--strip_sensors` | The training model drops the MJCF's sensors (IMU, subtree angular momentum), which the trainer never reads but MuJoCo Warp evaluates at every substep, including the post-constraint RNE pass | Dynamics unchanged; the referee's model is untouched |

## Key milestones (frozen referee, `fast_eval.py --backend batched --batch-envs 40`)

`wall_time` starts at `t_start`, after setup and the pre-clock compilation, and is taken when each checkpoint is snapshotted, so raw and net training time are the same number. The record run reused a VM that had trained before, so its pre-clock compilation hit a warm cache (`5.7 s`); on a fresh VM the same step took `200.2 s` (run A below), still before `t_start`.

| Checkpoint | Iter | Training wall | Aggregate return | Failed clips | Full 40-clip V2 JSON |
| --- | ---: | ---: | ---: | ---: | --- |
| Prior (`ckpt_002150`) | `2,150` | `167.97 s` | `0.82272` | `1 / 40` (`dance1_subject1`) | [`ckpt_002150_v2.json`](../../../reports/v2/instanttrack_speedrun_s0/ckpt_002150_v2.json) |
| Prior (`ckpt_002200`) | `2,200` | `172.30 s` | `0.80721` | `4 / 40` | [`ckpt_002200_v2.json`](../../../reports/v2/instanttrack_speedrun_s0/ckpt_002200_v2.json) |
| **Earliest `0/40` + `>=0.82` (`ckpt_002250`)** | **`2,250`** | **`175.94 s` (`2m 56s`)** | **`0.82683`** | **`0 / 40`** | [`ckpt_002250_rep_v2.json`](../../../reports/v2/instanttrack_speedrun_s0/ckpt_002250_rep_v2.json) |
| Same checkpoint, other referee run | `2,250` | `175.94 s` | `0.82743` | `1 / 40` (`jumps1_subject2`) | [`ckpt_002250_v2.json`](../../../reports/v2/instanttrack_speedrun_s0/ckpt_002250_v2.json) |

Checkpoints were written every 50 iterations; 1,800–3,000 were screened with InstantTrack's batched evaluator under the referee's solver settings, 2 replicas each ([`screen_eval.csv`](screen_eval.csv)). `ckpt_002250` was the first with no failure in either replica, and the referee was run on it and its two predecessors. [`referee_runs.csv`](referee_runs.csv) lists every referee run of both training runs.

## Against record 003 (same G4 type, seed, algorithm)

| | Record 003 | Record 004 |
| --- | ---: | ---: |
| Earliest qualifying checkpoint | iter `2,300`, `405.23 s` raw (`204.16 s` net) | iter `2,250`, **`175.94 s`** |
| Clock at iter 1,000 | `274.95 s` raw (`73.88 s` net) | `73.4 s` |
| Clock at iter 2,000 | `378.31 s` raw (`177.24 s` net) | `155.5 s` |
| Clock at iter 2,300 | `405.23 s` raw (`204.16 s` net) | `180.3 s` |
| Iterations 1,100 → 2,300 (evaluation sweeps running) | `106.65 s` | `98.5 s` |

That is **2.30× faster** on the leaderboard's raw clock and 1.16× against record 003's compile-excluded time. At equal iterations the clock runs 12 % ahead of record 003's net time.

## The referee is not reproducible at the threshold

Repeated referee runs of the same checkpoint differ, because the batched simulator is not bitwise reproducible and a clip at the edge of falling falls in some runs and not others. A fall costs that clip most of its return, so the aggregate moves too. Over both training runs, 6 of 21 referee runs on checkpoints 1,800–2,650 passed, and no checkpoint in that range passed every run ([`referee_runs.csv`](referee_runs.csv)). Record 003's checkpoints show the same edge oscillation (2,300 pass, 2,400 `1/40`, 2,466 pass), each evaluated once.

- **Run B (this record)**: `ckpt_002250` passed 1 of 2 runs.
- **Run A** (second full run, training commit `5ea291bb`, the first commit of the patch: same flags, with the update graphs captured after three eager updates): `ckpt_002100` at `165.83 s` passed 2 of 3 runs, `ckpt_002050` (`162.05 s`) 1 of 3, `ckpt_002500` (`198.52 s`) 1 of 2 and `ckpt_002650` (`211.04 s`) 1 of 2. Its JSONs and parity checks are in [`reports/v2/instanttrack_speedrun_s0_runA/`](../../../reports/v2/instanttrack_speedrun_s0_runA/). The first referee round of run A recorded the wrong training commit in its JSONs, which were therefore not committed; their results are listed in `referee_runs.csv`.

This record claims `ckpt_002250` and not run A's earlier `ckpt_002100` because `ckpt_002250` also passes the 2-clip parity check. On `ckpt_002100` and `ckpt_002050`, `dance1_subject1` fell in one backend and not the other.

## Parity & reproduction

- **2-clip serial vs batched referee parity (`ckpt_002250`)**: [`parity_ckpt_002250_2clips.json`](../../../reports/v2/instanttrack_speedrun_s0/parity_ckpt_002250_2clips.json) — **`PASS`** (`0 / 2` mismatched, `max|Δreturn| = 2.836e-03`, `max|Δterm| = 4.088e-04`; `dance1_subject1`: `0.81996` vs `0.82280`, `walk1_subject1`: `0.88755` vs `0.88969`)
- **Training log**: [`train.log`](train.log) (stdout), [`train_log.csv`](train_log.csv), [`args.json`](args.json)
- **Policy adapter**: [`baselines/instanttrack/policy.py`](../../../baselines/instanttrack/policy.py), unchanged
- **Reproduce on a fresh Colab G4**: [`launch.sh`](launch.sh) (`bash records/v2/004_instanttrack_speedrun/launch.sh all`) installs the pinned runtime, clones InstantTrack at `b9512a96`, applies the patch with `git am`, trains `PRESET[speedrun]` with `--seed 0` (the record run used this script's `train` stage with `BUDGET_MIN=5 CKPT_EVERY=50`), screens checkpoints 1,500–3,000 with 2 replicas, runs the referee on the first checkpoint without screened failures and its two predecessors, and checks parity on the earliest referee pass (exiting non-zero if none qualifies). To rerun the referee on the same checkpoint without overwriting the first report, set `SUFFIX` (e.g., `SUFFIX=_rep bash records/v2/004_instanttrack_speedrun/launch.sh eval 2250` writes `ckpt_002250_rep_v2.json` alongside `ckpt_002250_v2.json`). Run referee evaluations with BLAS threads capped per process, as `launch.sh` does: five uncapped processes ran about 100× slower than one
