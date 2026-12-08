#!/bin/bash
# Record 004: InstantTrack v1.4 speedrun on one Colab G4 (RTX PRO 6000 Blackwell), FULL_COLLISION.
#
# Run from anywhere inside this repository on a fresh Colab G4 VM:
#   bash records/v2/004_instanttrack_speedrun/launch.sh all            # setup, train, screen, earliest
#   bash records/v2/004_instanttrack_speedrun/launch.sh setup          # runtime, data, InstantTrack + patch
#   bash records/v2/004_instanttrack_speedrun/launch.sh train          # PRESET[speedrun], seed $SEED
#   bash records/v2/004_instanttrack_speedrun/launch.sh screen         # checkpoints 1500-3000, 2 replicas, batched
#   bash records/v2/004_instanttrack_speedrun/launch.sh eval ITER...   # frozen referee, 40 clips, batched
#   SUFFIX=_rep bash records/v2/004_instanttrack_speedrun/launch.sh eval ITER  # rerun referee, save to ckpt_<ITER>_rep_v2.json
#   bash records/v2/004_instanttrack_speedrun/launch.sh parity ITER    # 2-clip serial vs batched referee
#   bash records/v2/004_instanttrack_speedrun/launch.sh earliest       # referee on the first clean screen + 2 before, parity
#
# Env: SEED (0), BUDGET_MIN (6, minutes on the training clock), CKPT_EVERY (50), IT (InstantTrack checkout),
#      RUN (log directory), SKIP_PIP=1 (runtime already installed), PAR (4, referee evaluations at a time),
#      SUFFIX (empty; optional filename suffix for `eval`, e.g. SUFFIX=_rep to preserve earlier referee reports).
#
# The training code is InstantTrack v1.4.0 (b9512a96) plus instanttrack_speedrun.patch (3 commits by brunosag,
# applied with `git am`, which reproduces their commit hashes; the last one is the training commit).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BM=$(git -C "$HERE" rev-parse --show-toplevel)
IT=${IT:-/content/instanttrack}
SEED=${SEED:-0}
BUDGET_MIN=${BUDGET_MIN:-6}
CKPT_EVERY=${CKPT_EVERY:-50}
RUN=${RUN:-/content/runs/instanttrack_speedrun_s$SEED}
UPSTREAM=https://github.com/Huy-Quang-Dao/InstantTrack.git
UPSTREAM_COMMIT=b9512a96d4e82e6ddea9a6de3b03276888bbcb2c
ALGO=InstantTrack-v1.4-speedrun-FULL_COLLISION

setup() {
  nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader
  cd "$BM"
  if [ "${SKIP_PIP:-0}" != 1 ]; then
    pip -q install "mujoco==3.11.0" "mujoco-warp==3.11.0" "warp-lang==1.16.0" uv pytest
    pip -q install "mjlab @ git+https://github.com/mujocolab/mjlab.git@0fb8a681136be94ffc636a3dd423cabb97d91f10"
    pip -q install --no-deps --force-reinstall "mujoco==3.11.0" "mujoco-warp==3.11.0" "warp-lang==1.16.0"
  fi
  python3 scripts/fetch_lafan1.py
  python3 scripts/freeze_manifest.py --check
  python3 - <<'PY'
import sys, time
sys.path.insert(0, ".")
from benchmark.evaluator import constants as C
from benchmark.v2 import batched as B, spec as S
if __name__ == "__main__":
    t0 = time.perf_counter()
    refs = B._load_references(list(S.load_protocol_v2()["clip_ids"]), C.DATA_DIR, use_cache=True)
    print(f"warmed {len(refs)} referee reference NPZs in {time.perf_counter() - t0:.1f} s")
PY
  if [ ! -d "$IT/.git" ]; then
    git clone -q "$UPSTREAM" "$IT"
    git -C "$IT" checkout -q "$UPSTREAM_COMMIT"
    GIT_COMMITTER_NAME=brunosag GIT_COMMITTER_EMAIL=brunosag@users.noreply.github.com \
      git -C "$IT" -c user.name=brunosag -c user.email=brunosag@users.noreply.github.com \
      am -q --committer-date-is-author-date "$HERE/instanttrack_speedrun.patch"
  fi
  git -C "$IT" log --oneline -4
  (cd "$IT" && uv sync 2>&1 | tail -2)
  python3 "$BM/baselines/instanttrack/vm/patch_full_collision.py" --constants "$IT/src/instanttrack/g1/g1_constants.py" \
    --mjcf "$BM/assets/g1/g1.xml" --motion-dir "$BM/data/lafan1_g1" --nconmax 256 --njmax 1024
  (cd "$IT" && .venv/bin/python -c "import torch, mjlab, instanttrack; print('training env ok', torch.__version__, torch.cuda.get_device_name(0))")
}

train() {
  mkdir -p "$RUN"
  cd "$IT"
  source scripts/presets.sh
  local cmd=(.venv/bin/python -u -m instanttrack.train --log_dir "$RUN" ${PRESET[speedrun]} --seed "$SEED"
             --max_hours "$(python3 -c "print($BUDGET_MIN / 60)")" --ckpt_every "$CKPT_EVERY" --ckpt_minutes 0)
  printf '%s\n' "commit $(git rev-parse HEAD)" "${cmd[*]}" > "$RUN/cmd.txt"
  "${cmd[@]}" 2>&1 | tee "$RUN/stdout.log"
}

screen() {  # InstantTrack's batched evaluator with the referee's solver settings, 2 replicas per checkpoint: a filter for
  # choosing which checkpoints the referee evaluates, not a substitute for it. Checkpoints outside
  # [SCREEN_FROM, SCREEN_TO] (default 1500-3000) are moved to $RUN/unscreened first.
  mkdir -p "$RUN/unscreened"
  for f in "$RUN"/ckpt_*.pt; do
    local i=$((10#$(basename "$f" .pt | cut -c6-)))
    if [ "$i" -lt "${SCREEN_FROM:-1500}" ] || [ "$i" -gt "${SCREEN_TO:-3000}" ]; then mv "$f" "$RUN/unscreened/"; fi
  done
  cd "$IT"
  IT_SOLVER=ref .venv/bin/python tools/eval_batch.py --run_dir "$RUN" --group 13 --reps 2 2>&1 | tee "$RUN/screen.log"
}

wall_of() { python3 -c "import torch, sys; print('%.2f' % torch.load(sys.argv[1], map_location='cpu', weights_only=False)['wall_time'])" "$1"; }

referee() {  # referee ITER OUT_JSON [fast_eval args...]
  local it ck
  it=$(printf "%06d" "$1"); ck="$RUN/ckpt_$it.pt"; shift
  local out=$1; shift
  (cd "$BM" && V2_EVALUATOR_GIT_SHA=$(git rev-parse HEAD) python3 scripts/v2/fast_eval.py "$@" \
    --policy-file baselines/instanttrack/policy.py:make_policy --checkpoint "$ck" --algorithm "$ALGO" \
    --training-commit "$(git -C "$IT" rev-parse HEAD)" --training-wall-s "$(wall_of "$ck")" --seed 0 --cache-references \
    --out "$out")
}

evaluate() {  # 40 clips, batched, $PAR checkpoints at a time. The referee policy runs in NumPy on the CPU: each
  # process gets nproc / PAR BLAS threads (uncapped, 5 parallel processes ran ~100x slower than one)
  mkdir -p "$RUN/v2"
  local gpu nt
  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/^NVIDIA //; s/ Server Edition$//')
  nt=$(( $(nproc) / ${PAR:-4} )); [ "$nt" -ge 1 ] || nt=1
  export OMP_NUM_THREADS=$nt OPENBLAS_NUM_THREADS=$nt MKL_NUM_THREADS=$nt
  local sfx=${SUFFIX:-}
  for it in "$@"; do
    local i
    i=$(printf "%06d" "$it")
    referee "$it" "$RUN/v2/ckpt_${i}${sfx}_v2.json" --backend batched --batch-envs 40 --gpu-name "$gpu" --gpu-count 1 \
      > "$RUN/v2/ckpt_${i}${sfx}.log" 2>&1 &
    while [ "$(jobs -rp | wc -l)" -ge "${PAR:-4}" ]; do wait -n || true; done
  done
  wait
  for it in "$@"; do
    python3 - "$RUN/v2/ckpt_$(printf "%06d" "$it")${sfx}_v2.json" <<'PY' | tee -a "$RUN/v2/summary.txt"
import json, sys
d = json.load(open(sys.argv[1])); ev, ck = d["evaluation"], d["checkpoints"][0]
fails = [c["clip"] for c in ck["per_clip"] if c["failed"]]
print(f"{sys.argv[1].split('/')[-1]}: wall {ck['training_wall_s']} s | return {ev['aggregate_normalized_return']:.5f} | failed {ev['failed_clips']} {fails}")
PY
  done
}

parity() {  # 3 referee processes (2 serial workers, 1 batched)
  mkdir -p "$RUN/v2"
  local i nt
  i=$(printf "%06d" "$1")
  nt=$(( $(nproc) / 4 )); [ "$nt" -ge 1 ] || nt=1
  export OMP_NUM_THREADS=$nt OPENBLAS_NUM_THREADS=$nt MKL_NUM_THREADS=$nt
  referee "$1" "$RUN/v2/_parity_serial_2clips.json" --backend workers --workers 2 --clips walk1_subject1 dance1_subject1 \
    > "$RUN/v2/_parity_serial.log" 2>&1 &
  referee "$1" "$RUN/v2/_parity_batched_2clips.json" --backend batched --batch-envs 2 --clips walk1_subject1 dance1_subject1 \
    > "$RUN/v2/_parity_batched.log" 2>&1 &
  wait
  (cd "$BM" && python3 scripts/v2/compare_evals.py --a "$RUN/v2/_parity_serial_2clips.json" --b "$RUN/v2/_parity_batched_2clips.json" \
    --tol-return 0.01 --tol-terms 0.01 --out "$RUN/v2/parity_ckpt_${i}_2clips.json") | tail -3
}

earliest() {  # referee on the first screened checkpoint without failures and its two predecessors, then parity on the
  # earliest of them that passes
  local its sel
  its=$(python3 - "$RUN/eval_r2.csv" <<'PY'
import csv, sys
rows = sorted(csv.DictReader(open(sys.argv[1])), key=lambda r: int(r["iteration"]))
ok = [i for i, r in enumerate(rows) if float(r["n_failed"]) == 0 and float(r["norm_return"]) >= 0.82]
print(" ".join(rows[j]["iteration"] for j in range(max(ok[0] - 2, 0), ok[0] + 1)) if ok else "")
PY
)
  [ -n "$its" ] || { echo "no screened checkpoint without failures" >&2; return 1; }
  echo "referee on: $its"
  evaluate $its
  sel=$(python3 - "$RUN/v2" $its <<'PY'
import json, sys
for it in sys.argv[2:]:
    d = json.load(open(f"{sys.argv[1]}/ckpt_{int(it):06d}_v2.json")); ev = d["evaluation"]
    if ev["failed_clips"] == 0 and ev["aggregate_normalized_return"] >= 0.82:
        print(it); break
PY
)
  if [ -n "$sel" ]; then echo "earliest referee pass: $sel"; parity "$sel"; else echo "no referee pass among $its" >&2; return 1; fi
}

case "${1:-all}" in
  setup) setup ;;
  train) train ;;
  screen) screen ;;
  eval) shift; evaluate "$@" ;;
  parity) parity "$2" ;;
  earliest) earliest ;;
  all) setup; train; screen; earliest ;;
  *) echo "unknown stage $1" >&2; exit 2 ;;
esac
