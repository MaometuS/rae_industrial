#!/usr/bin/env bash
# RAE-DiT industrial anomaly detection: full experiment matrix (A-G, J, K + noise ablations).
# Corruption: SimpleNet-style (default) for every arm except A (original flow path).
# Writes only to results_dit_iad/<exp_id>/.
#
# Usually launched through one of the two presets:
#   bash run_dit_iad_default.sh      # no memory optimizations (> 30 GB VRAM)
#   bash run_dit_iad_efficient.sh    # all memory optimizations (24 GB VRAM)
# This script is the shared engine; MEM picks the memory preset (auto/full/low).
#
#   bash run_dit_iad.sh                                                   # train+eval A–G, carpet + screw, seed 0
#   EXPT="A B C" CATS="carpet screw" SEEDS="0 1" bash run_dit_iad.sh       # subset / more seeds
#   STAGE=eval EXPT="A" T_VALUES="0.1,0.3,0.5,0.7,0.9" bash run_dit_iad.sh # eval-only noise sweep (flow path: A)
#   STAGE=train STEPS=500 EXPT="A" bash run_dit_iad.sh                     # quick smoke run
#   ADAPTOR=mlp EXPT="F" bash run_dit_iad.sh                               # swap the adaptor family
#   SIGMA=0.05 EXPT="B J" bash run_dit_iad.sh                             # SimpleNet-style noise level
#   SIGMA="0.5 1.5" EXPT="J" bash run_dit_iad.sh                          # sigma ~ U(0.5, 1.5) per sample
#   STAGE=eval EXPT="A B" SCORES="latent_l2" bash run_dit_iad.sh          # extra scoring, no retraining
#   EXPT="A_guard" SCORES="latent_cos,dec_diff,fm" MODES="single,multi,ode" T_VALUES="0.3,0.5,0.7" \
#     REPEATS=4 FM_T="0.1,0.3,0.5,0.7,0.9" bash run_dit_iad.sh            # A as a generative model
#   BATCH=1 GRAD_ACCUM=8 EXPT="A" bash run_dit_iad.sh                     # tighter memory
#   MEM=low bash run_dit_iad.sh                                           # force 24 GB preset
#   MEM=full BATCH=4 GRAD_ACCUM=2 bash run_dit_iad.sh                     # big GPU: fastest settings
#   (MEM defaults to auto: low below 30 GB VRAM, full above)
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
MVTEC_ROOT=${MVTEC_ROOT:-/po1/rakhimov/datasets/mvtec_anomaly_detection}
RAE_ROOT=${RAE_ROOT:-$HERE/../rae_fidelity/RAE}
OUT=${OUT:-$HERE/results_dit_iad}
ENV_NAME=${ENV_NAME:-rae}
CATS=${CATS:-"carpet screw"}  # one texture + one object
SEEDS=${SEEDS:-"0"}
# per_category (default): one DiT per category, the standard one-class MVTec setting;
# joint: one model for all categories (multi-class setting; jobs 152776 / 153649).
# per_category results go to $OUT/per_category/seed<S>/, joint ones to $OUT/seed<S>/.
# An experiment whose config says scope: joint (A_scratch_joint, ...) is trained once on all
# CATS and evaluated per category from joint_best.pt, unless SCOPE is set explicitly.
SCOPE_SET=${SCOPE+set}
SCOPE=${SCOPE:-per_category}
SCOPE_ENV=$SCOPE
# Heavy files (checkpoints) live outside the repo, mirroring the results layout:
#   results:     $OUT/[per_category/]seed<S>/<exp_id>/   (CSVs, reports, logs, viz)
#   checkpoints: $CKPT_ROOT/[per_category/]seed<S>/<exp_id>/
CKPT_ROOT=${CKPT_ROOT:-/po1/rakhimov/training/rae_dit_iad}
# KEEP_CKPT=0 (default): delete a checkpoint as soon as its evaluation succeeded
# (only when this invocation trained it: STAGE="train eval"). With
# SCOPE=per_category and STAGE="train eval" each category is then trained, evaluated
# and deleted in turn, so a run holds at most one ~3.5 GB checkpoint at a time.
KEEP_CKPT=${KEEP_CKPT:-0}
# KEEP_RESULTS=1: add to the experiment's existing results instead of archiving them on a
# fresh training (more categories for the same run, or several workers on one arm)
KEEP_RESULTS=${KEEP_RESULTS:-0}
EXPT=${EXPT:-"A B C D E F G J K"}
STAGE=${STAGE:-"train eval"}      # "train", "eval" or "train eval"
STEPS=${STEPS:-""}                # empty = config default (4000)
BATCH=${BATCH:-2}                 # micro-batch
GRAD_ACCUM=${GRAD_ACCUM:-4}       # effective batch = BATCH * GRAD_ACCUM
EVAL_BATCH=${EVAL_BATCH:-8}       # no-grad inference can use a larger batch
# MEM=auto|full|low. full = fastest (no recompute, EMA on GPU); low = fits a 24 GB
# card (activation recompute + CPU EMA). auto picks 'low' below 30 GB of VRAM.
MEM=${MEM:-auto}
# reduce allocator fragmentation on 24 GB cards
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
MODES=${MODES:-"single"}          # single | multi | ode (comma list = sweep)
T_USER=${T_VALUES+set}            # did the caller set T_VALUES explicitly?
T_VALUES=${T_VALUES:-"0.5"}       # A only (flow path); SimpleNet arms default to their trained sigma
REPEATS=${REPEATS:-1}             # repetitions for mode=multi
ODE_STEPS=${ODE_STEPS:-50}
VIZ=${VIZ:-6}
LAMBDA_LAT=${LAMBDA_LAT:-""}      # override latent-term weight (experiments D/E)
ADAPTOR=${ADAPTOR:-""}            # override adaptor type (experiments F/G)
SIGMA=${SIGMA:-""}                # override SimpleNet-style noise sigma (every arm but A)
SDPA=${SDPA:-""}                  # attention kernels for training: auto | math (NaN debugging)
SCORES=${SCORES:-"pixel latent_cos disc"}  # each arm scored with each: pixel | latent_cos | latent_l2 | disc
# (a comma list in one item = one eval computing all of them; localization variants
# such as fuse_dec, disc+s4, latent_cos+gf, oracle16: see iad/infer.py)
# Flow-path arms (A*): a comma list of latent_cos, latent_l2, pixel, dec_diff scores every
# MODES x T_VALUES setting from shared passes; fm adds the density scores (flow-matching
# error of the fine-tuned DiT, and minus the released DiT's) at the FM_T noise levels.
BLUR_SWEEP=${BLUR_SWEEP:-""}      # e.g. "0,2,4,8": one row per blur sigma
DROP_UNITS=${DROP_UNITS:-""}      # dropout arm: "element token" or element,token evals every checkpoint once per mask unit
                                  # (the comma form passes through slurm_dit_iad.sh QENV, whose entries have no spaces)
FM_T=${FM_T:-""}                  # noise levels of score fm (empty = T_VALUES), REPEATS draws each

# letter -> config file
config_for() {
  case "$1" in
    A) echo "$HERE/configs/A_flow_matching.yaml" ;;
    B) echo "$HERE/configs/B_image_l1.yaml" ;;
    C) echo "$HERE/configs/C_image_l1_decfinetune.yaml" ;;
    D) echo "$HERE/configs/D_image_l1_latent.yaml" ;;
    E) echo "$HERE/configs/E_image_l1_latent_decfinetune.yaml" ;;
    F) echo "$HERE/configs/F_image_l1_adaptor.yaml" ;;
    G) echo "$HERE/configs/G_image_l1_adaptor_decfinetune.yaml" ;;
    J) echo "$HERE/configs/J_latent_simplenet_nodecoder.yaml" ;;
    K) echo "$HERE/configs/K_latent_simplenet_adaptor.yaml" ;;
    J2) echo "$HERE/configs/J2_latent_sigma05_15.yaml" ;;
    K2) echo "$HERE/configs/K2_latent_adaptor_sigma05_15.yaml" ;;
    J3) echo "$HERE/configs/J3_latent_swap.yaml" ;;
    J4) echo "$HERE/configs/J4_latent_dtd.yaml" ;;
    J5) echo "$HERE/configs/J5_latent_mix.yaml" ;;
    K5) echo "$HERE/configs/K5_latent_adaptor_mix.yaml" ;;
    *) echo "$HERE/configs/$1.yaml" ;;   # full basename, e.g. noise_sigma02
  esac
}

# conda's activation scripts read unset variables (e.g. PS1 in batch jobs), which
# `set -u` turns into a fatal error: relax it around conda only. Skip activation
# entirely when the env is already active (slurm_dit_iad.sh activates it).
if [ "${CONDA_DEFAULT_ENV:-}" != "$ENV_NAME" ]; then
  set +u
  CONDA_BIN=${CONDA_EXE:-$(command -v conda || true)}
  [ -n "$CONDA_BIN" ] || { echo "conda not found (source conda.sh first)"; exit 1; }
  eval "$("$CONDA_BIN" shell.bash hook)"
  conda activate "$ENV_NAME" || { echo "cannot activate conda env '$ENV_NAME'"; exit 1; }
  set -u
fi
python -c "import torch; assert torch.cuda.is_available(), 'no GPU visible'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
[ -d "$RAE_ROOT/models" ] || { echo "RAE weights not found under $RAE_ROOT/models"; exit 1; }
python "$HERE/../latent_draem/latent_draem.py" --help >/dev/null || {
  echo "latent_draem/latent_draem.py not runnable; shared utilities unavailable"; exit 1; }
if [ "$MEM" = "auto" ]; then
  if python -c "import torch,sys; sys.exit(0 if torch.cuda.get_device_properties(0).total_memory < 30*1024**3 else 1)"; then
    MEM=low
  else
    MEM=full
  fi
fi
case "$MEM" in full|low) ;; *) echo "MEM must be auto, full or low (got '$MEM')"; exit 1 ;; esac
case "$SCOPE" in per_category|joint) ;; *) echo "SCOPE must be per_category or joint (got '$SCOPE')"; exit 1 ;; esac
echo "scope: $SCOPE"
echo "memory preset: MEM=$MEM (grad_checkpoint=$([ "$MEM" = low ] && echo on || echo off), ema_device=$([ "$MEM" = low ] && echo cpu || echo cuda))"
mkdir -p "$OUT"

for exp in $EXPT; do
  if [ "$exp" = knn ] || [ "$exp" = knn_unified ]; then
    # frozen-token kNN control: no training, no seeds; results in $OUT/<scope>/knn/knn_frozen/
    # (knn_unified: one bank of all CATS, results in .../knn/knn_unified/)
    if [ "$SCOPE" = joint ]; then KD="$OUT/knn"; else KD="$OUT/$SCOPE/knn"; fi
    mkdir -p "$KD"
    echo "=== knn control cats=$CATS ==="
    # shellcheck disable=SC2086
    python "$HERE/rae_dit_iad.py" knn --config "$(config_for J5)" --rae-root "$RAE_ROOT" \
      --mvtec-root "$MVTEC_ROOT" --out "$KD" --categories $CATS \
      $([ "$exp" = knn_unified ] && echo --unified) \
      2>&1 | tee -a "$KD/knn.log"
    continue
  fi
  CFG=$(config_for "$exp")
  [ -f "$CFG" ] || { echo "unknown experiment '$exp' (no $CFG)"; exit 1; }
  SCOPE=$SCOPE_ENV
  if [ -z "$SCOPE_SET" ] && grep -q "^scope: *joint" "$CFG"; then SCOPE=joint; fi
  for SEED in $SEEDS; do
    # one directory per seed: checkpoints/config of different seeds never collide
    if [ "$SCOPE" = joint ]; then REL="seed${SEED}"; else REL="$SCOPE/seed${SEED}"; fi
    RUN_DIR="$OUT/$REL"
    CK_DIR="$CKPT_ROOT/$REL"
    ID=$(sed -n 's/^  id: *\([^ #]*\).*/\1/p' "$CFG" | head -1)
    mkdir -p "$RUN_DIR" "$CK_DIR"
    # one category at a time (train -> eval -> delete) when checkpoints are not kept
    if [ "$SCOPE" = per_category ] && [ "$KEEP_CKPT" = 0 ] \
       && [[ " $STAGE " == *" train "* && " $STAGE " == *" eval "* ]]; then
      PASSES=$CATS
    else
      PASSES="__all__"
    fi
    FIRST=1; [ "$KEEP_RESULTS" = 1 ] && FIRST=0
    for PASS in $PASSES; do
    if [ "$PASS" = "__all__" ]; then PCATS=$CATS; else PCATS=$PASS; fi

    if [[ " $STAGE " == *" train "* ]]; then
      # shellcheck disable=SC2086
      EXTRA=""
      [ -n "$STEPS" ] && EXTRA="$EXTRA --steps $STEPS"
      [ -n "$LAMBDA_LAT" ] && EXTRA="$EXTRA --lambda-latent $LAMBDA_LAT"
      [ -n "$ADAPTOR" ] && EXTRA="$EXTRA --adaptor $ADAPTOR"
      [ -n "$SIGMA" ] && EXTRA="$EXTRA --noise-sigma $SIGMA"
      [ -n "$SDPA" ] && EXTRA="$EXTRA --sdpa $SDPA"
      case "$MEM" in
        full) EXTRA="$EXTRA --no-grad-checkpoint --ema-device cuda" ;;
        low)  EXTRA="$EXTRA --grad-checkpoint --ema-device cpu" ;;
      esac
      KEEP_RES=""; [ "$FIRST" = 1 ] || KEEP_RES="--keep-results"
      echo "=== train exp=$exp seed=$SEED cats=$PCATS ==="
      # shellcheck disable=SC2086
      python "$HERE/rae_dit_iad.py" train \
        --config "$CFG" --rae-root "$RAE_ROOT" --mvtec-root "$MVTEC_ROOT" \
        --out "$RUN_DIR" --ckpt-dir "$CK_DIR" --categories $PCATS --seed "$SEED" \
        --batch-size "$BATCH" --grad-accum "$GRAD_ACCUM" --scope "$SCOPE" $EXTRA $KEEP_RES \
        2>&1 | tee -a "$RUN_DIR/train_${exp}.log"
    fi

    if [[ " $STAGE " == *" eval "* ]]; then
      # SimpleNet-style arms (all but A) add no test-time noise: unless T_VALUES was set
      # explicitly, let eval use the checkpoint's own training sigma instead of 0.5
      T_ARG="--t $T_VALUES"; T_SHOW="$T_VALUES"
      if [ -z "$T_USER" ] && grep -q "^  corruption: simplenet" "$CFG"; then
        T_ARG=""; T_SHOW="trained sigma"
      fi
      # one eval per drop unit (dropout arm), all on the one checkpoint trained above;
      # without DROP_UNITS a single eval and no --drop-unit
      DU_LIST=${DROP_UNITS//,/ }
      for DU in ${DU_LIST:-_}; do
      DU_ARG=""; [ "$DU" = _ ] || DU_ARG="--drop-unit $DU"
      for SC in $SCORES; do
        echo "=== eval exp=$exp seed=$SEED (mode=$MODES t=$T_SHOW score=$SC${DU_ARG:+ $DU_ARG}) ==="
        # shellcheck disable=SC2086
        python "$HERE/rae_dit_iad.py" eval \
          --config "$CFG" --rae-root "$RAE_ROOT" --mvtec-root "$MVTEC_ROOT" \
          --out "$RUN_DIR" --ckpt-dir "$CK_DIR" --categories $PCATS --seed "$SEED" \
          --mode "$MODES" $T_ARG --score "$SC" --repeats "$REPEATS" \
          --ode-steps "$ODE_STEPS" --batch-size "$EVAL_BATCH" --viz "$VIZ" \
          ${BLUR_SWEEP:+--blur-sweep "$BLUR_SWEEP"} ${FM_T:+--fm-t "$FM_T"} $DU_ARG \
          2>&1 | tee -a "$RUN_DIR/eval_${exp}.log"
      done
      done
    fi

    # every train/eval above ran under set -e + pipefail: reaching here means they
    # all succeeded, so this pass's checkpoints are no longer needed
    # (only checkpoints this invocation trained: an eval-only rerun never deletes)
    if [ "$KEEP_CKPT" = 0 ] && [ -n "$ID" ] \
       && [[ " $STAGE " == *" train "* && " $STAGE " == *" eval "* ]]; then
      if [ "$PASS" = "__all__" ]; then
        rm -f "$CK_DIR/$ID/"*_best.pt "$CK_DIR/$ID/"*_last.pt
      else
        rm -f "$CK_DIR/$ID/${PASS}_best.pt" "$CK_DIR/$ID/${PASS}_last.pt"
      fi
      echo "=== deleted checkpoints of exp=$exp seed=$SEED cats=$PCATS (KEEP_CKPT=0) ==="
    fi
    FIRST=0
    done   # passes
  done
done

R="$OUT"; [ "$SCOPE" = joint ] || R="$OUT/$SCOPE"
echo "Reports: $R/seed*/**/report.md   CSVs: $R/seed*/**/results.csv   Grids: $R/seed*/**/viz/"
