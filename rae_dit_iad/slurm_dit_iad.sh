#!/bin/bash
#SBATCH --job-name=RAE_DIT_IAD
###########RESOURCES###########
#SBATCH --partition=48-4
#SBATCH --gres=gpu:4
#SBATCH --mem=100G
#SBATCH --cpus-per-task=8
###############################
#SBATCH --output=RAE_DIT_IAD_%j.out
#SBATCH --error=RAE_DIT_IAD_%j.err
#SBATCH -v
#
# RAE-DiT IAD runs on one 4-GPU node. Default (PLAN=ad2): the best configuration (J5,
# J5 on a 32x32 grid) and the kNN control on MVTec AD 2. PLAN=locpx: the pixel-head arm of
# PLAN=loc again (job 163739 lost it). PLAN=loc: localization ablation on 5 MVTec
# categories (J5, J5 + pixel head, J5 on a 32x32 grid). PLAN=loco: MVTec LOCO (J5, A, J3, kNN). PLAN=all: every experiment, one
# DiT per category. PLAN=structured: J3-J5, K5 (+ A, J2). PLAN=next: J2, K2, A@1, A@2.
# PLAN=matrix: the 9 arms (A-G, J, K) + 3 noise ablations = 12 runs.
# The pipeline is single-process (one model per GPU, no DDP), so instead of torchrun
# each GPU gets its own queue of experiments and works through it with run_dit_iad.sh
# (train + eval, both pixel and latent_cos scores). Submit from rae_dit_iad/:
#
#   sbatch slurm_dit_iad.sh                           # PLAN=ad2: MVTec AD 2, J5 J5_grid32 kNN
#   PLAN=closing sbatch slurm_dit_iad.sh              # closing test: generative A + from-scratch controls
#   PLAN=confirm sbatch slurm_dit_iad.sh              # closing-test confirmation: A_scratch seeds 1-2, A_pretrained_lr1e4
#   PLAN=multiclass sbatch slurm_dit_iad.sh           # unified (one model, 15 categories): joint A, J5 + unified kNN
#   PLAN=dropflow sbatch slurm_dit_iad.sh             # dropout flow (A_dropflow_scratch), 5 categories x seeds 0, 1
#   PLAN=mcrerun sbatch slurm_dit_iad.sh              # rerun of the runs jobs 232898 / 232899 lost to a full disk
#   PLAN=stab sbatch slurm_dit_iad.sh                 # spike guard / lr 1e-5 on the diverged runs
#   PLAN=full15 sbatch slurm_dit_iad.sh               # J5_grid32_guard + kNN, 15 MVTec AD cats
#   SEEDS="1 2" PLAN=full15 sbatch slurm_dit_iad.sh   # the same at seeds 1 and 2 (no kNN)
#   PLAN=draem sbatch slurm_dit_iad.sh                # exact DRAEM on the 5 loc categories
#   PLAN=draemdec sbatch slurm_dit_iad.sh             # the same with the decoder fine-tuned
#   PLAN=locpx sbatch slurm_dit_iad.sh                # J5_pixel_head rerun
#   PLAN=loc sbatch slurm_dit_iad.sh                  # localization ablation
#   PLAN=loco sbatch slurm_dit_iad.sh                 # MVTec LOCO, J5 A J3 + kNN
#   PLAN=full sbatch slurm_dit_iad.sh                 # J5, K5 on all 15 MVTec categories
#   PLAN=seeds sbatch slurm_dit_iad.sh                # J5 and K5 at seeds 1, 2 (job 158993)
#   PLAN=samelr sbatch slurm_dit_iad.sh               # A@2 J J3 K5 at lr 2e-5 (job 158355)
#   PLAN=retry sbatch slurm_dit_iad.sh                # the 7 arms job 156032 lost (job 158158)
#   PLAN=all sbatch slurm_dit_iad.sh                  # 20 runs x 2 categories (carpet, screw)
#   CATS="carpet grid hazelnut screw transistor" sbatch slurm_dit_iad.sh  # the 5 pilot categories
#   STEPS=2000 sbatch slurm_dit_iad.sh                # half the steps per category model
#   SCOPE=joint PLAN=next sbatch slurm_dit_iad.sh     # the multi-class (joint) runs
#   PLAN=next sbatch slurm_dit_iad.sh                 # J2 K2 A@1 A@2
#   PLAN=matrix sbatch slurm_dit_iad.sh               # the full A-K matrix again
#   SEEDS="0 1 2" PLAN=matrix sbatch slurm_dit_iad.sh # three seeds (~3x the time)
#   SKIP_TESTS=1 STEPS=200 sbatch slurm_dit_iad.sh    # quick smoke run of everything
#   bash slurm_dit_iad.sh --setup-env                  # only build the conda env (login node)
#   STAGE=eval ONLY="A C" sbatch slurm_dit_iad.sh      # re-evaluate some arms, no training
#
# Everything the run needs is fetched automatically on first use (needs internet; if
# compute nodes are offline, run the --setup-env line once on the login node first):
#   - the official RAE code (bytetriper/RAE, pinned commit) into ../rae_fidelity/RAE
#     (the rae_industrial repo only stores a pointer to it, so a fresh clone is empty)
#   - the conda env (same recipe as ../rae_fidelity/run_cluster.sh)
#   - the three RAE checkpoints this pipeline loads + the DINOv2-B encoder (HF cache)

set -uo pipefail

# ---- paths (edit for your cluster) ------------------------------------------
ENV_NAME=${ENV_NAME:-rae}                       # conda env with torch 2.8 (README)
CONDA_SH=${CONDA_SH:-~/anaconda3/etc/profile.d/conda.sh}
export MVTEC_ROOT=${MVTEC_ROOT:-/po1/rakhimov/datasets/mvtec_anomaly_detection}
HERE=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
export RAE_ROOT=${RAE_ROOT:-$HERE/../rae_fidelity/RAE}
export OUT=${OUT:-$HERE/results_dit_iad}
export ENV_NAME
export SEEDS=${SEEDS:-"0"}
export STEPS=${STEPS:-""}                        # empty = config default (4000)

# ---- one queue per GPU ----------------------------------------------------------
# An entry is an experiment (letter or config basename), optionally with @SEED to
# run that entry at one seed only (overrides SEEDS), e.g. "A@1", and/or with :CATS to
# run it on its own comma-separated categories (overrides CATS), e.g. "J5:tile,wood".
#   PLAN=ad2    (default) MVTec AD 2 (8 categories, AD2_ROOT; test_public only, the
#               private splits have no labels): J5 (one GPU, all 8), J5_grid32 (split over
#               three GPUs) and the frozen-token kNN control. Each checkpoint is scored with
#               AD2_SCORES at AD2_BLURS before it is deleted. Rows add AUPRO@0.05 and pixel
#               F1-max (MVTec AD 2's AU-PRO_0.05 / SegF1 counterparts). Results in
#               results_dit_iad_ad2/, checkpoints in CKPT_ROOT/../rae_dit_iad_ad2.
#   PLAN=closing  the closing test on all 15 MVTec AD categories at 16x16 tokens.
#               GPUs 0-1: A_guard (RAE's own flow-matching objective, normal images only),
#               evaluated as a generative model for the first time: restoration by one
#               Euler step, by CLOSING_REPEATS noise draws and by ODE sampling
#               (CLOSING_MODES) at noise levels CLOSING_T, read as latent_cos and dec_diff,
#               plus the density scores fm at CLOSING_FM_T (iad/infer.py fm_error_maps);
#               then A_scratch_lr1e4, the same from a randomly initialised DiT.
#               GPUs 2-3: J5_scratch, then J5_scratch_lr1e4 (J5 from a randomly initialised
#               DiT at lr 2e-5 / 1e-4): what the ImageNet prior adds to the restorer.
#               References already on disk: kNN and J5 on the same 15 categories.
#               Results in results_dit_iad_closing/, checkpoints in
#               CKPT_ROOT/../rae_dit_iad_closing. The first arm of each queue is the
#               decisive one (~14 h); the second roughly doubles the job.
#   PLAN=confirm  confirmation of the PLAN=closing result on all 15 MVTec AD categories,
#               split by category over the 4 GPUs (each GPU runs all three runs on its own
#               categories): A_scratch_lr1e4 at seeds 1 and 2, and A_pretrained_lr1e4 (the
#               released DiT with A_scratch_lr1e4's recipe: lr 1e-4, warm-up EMA) at seed 0.
#               Evaluated as in PLAN=closing but with the narrower grid CONFIRM_SCORES,
#               CONFIRM_MODES, CONFIRM_T, CONFIRM_FM_T, CONFIRM_REPEATS, CONFIRM_BLURS.
#               Pre-declared success criterion, setting multi, t = 0.7, latent_cos, blur 4:
#               A_scratch_lr1e4 passes if the 3-seed mean AUPRO over 15 categories (seeds
#               0-2) is >= 0.899 and each of seeds 1 and 2 is >= 0.894. A_pretrained_lr1e4:
#               if within 0.005 image AUROC and 0.01 AUPRO of A_scratch_lr1e4 seed 0 in that
#               setting, the closing-test gap was the recipe, not the initialisation;
#               otherwise the ImageNet init hurts. Results join results_dit_iad_closing/
#               (seed dirs), checkpoints in CKPT_ROOT/../rae_dit_iad_closing. Expected run
#               time: about 20 h (three 15-category runs on 4 GPUs).
#   PLAN=multiclass  the multi-class (unified) setting on all 15 MVTec AD categories: ONE
#               label-free model per run on the pooled train images (scope: joint, the DiT
#               always gets the null class), evaluated per category from joint_best.pt.
#               GPU 0: A_scratch_joint seed 0 (60000 steps); GPU 1: seed 1; GPU 2:
#               A_scratch_joint_long (100000 steps); GPU 3: the unified kNN (one bank of all
#               15 categories' train tokens; adds how often a token's neighbour is of another
#               category), then J5_scratch_joint (60000 steps). A queues are evaluated as in
#               PLAN=confirm, the J5 queue as J5_scratch_lr1e4 of PLAN=closing. Results in
#               results_dit_iad_multiclass/seed*/ (joint layout), checkpoints in
#               CKPT_ROOT/../rae_dit_iad_multiclass.
#   PLAN=dropflow  the dropout-flow pilot: A_dropflow_scratch (Dinomaly's noisy-bottleneck
#               dropout as a forward process, z_t = m * z_0 with m ~ Bernoulli(1 - t), the DiT
#               predicting the clean latent; G-scratch with only the corruption changed) on
#               carpet, grid, hazelnut, screw, transistor at seeds 0 and 1, one DiT per
#               category (10 runs, 3 / 3 / 2 / 2 per GPU). Scored with latent_cos at
#               single, multi and clean (no mask: the Dinomaly-like readout), t = 0.2, 0.5,
#               0.7, 0.9, blur sweep; every checkpoint is evaluated once per mask unit
#               (DROP_UNITS="element token"; the token pass adds single and multi rows with
#               whole-token masks). Results in results_dit_iad_dropflow/, checkpoints in
#               CKPT_ROOT/../rae_dit_iad_dropflow.
#   PLAN=mcrerun  rerun of what the disk-full failures of jobs 232898 (PLAN=multiclass) and
#               232899 (PLAN=dropflow) lost: /po1 filled up while writing ~9 GB joint
#               checkpoints (one slim checkpoint was even written truncated, without an error).
#               GPU 0: A_scratch_joint seed 0; GPU 1: seed 1; GPU 2: A_scratch_joint_long;
#               GPU 3: the 4 missing A_dropflow_scratch runs (seed 0 on carpet, grid, hazelnut,
#               seed 1 on transistor). The recipe is unchanged; the joint configs now keep only
#               the eval-only best checkpoint (not resumable) and every checkpoint write is
#               verified. A_scratch_joint_long (100000 steps) is reported "not obtained" if it
#               hits the time limit. A queues are evaluated as in PLAN=multiclass, GPU 3 as in
#               PLAN=dropflow; results join results_dit_iad_multiclass/ and, for GPU 3,
#               results_dit_iad_dropflow/ (per-queue QENV).
#   PLAN=stab   training stability on the two runs that diverged around step 750: AD 2
#               fruit_jelly (J5_grid32, job 184312) and MVTec transistor (DR_draem, job
#               184325). Arms: J5_grid32_guard and DR_draem_guard (loss-spike guard:
#               skip outliers, roll back + halve the lr when they persist) and
#               J5_grid32_lr1e5 (half the lr, no guard), the latter also on transistor
#               and cable to price the lower lr. AD 2 rows join results_dit_iad_ad2/,
#               MVTec rows results_dit_iad_loc/ (per-queue QENV), next to the runs they fix.
#   PLAN=full15 J5_grid32 (FULL15_ARM, default J5_grid32_guard) on all 15 MVTec AD
#               categories + the frozen-token kNN control (seed 0 only), scored with
#               FULL15_SCORES at FULL15_BLURS. Results in results_dit_iad_full15/,
#               checkpoints in CKPT_ROOT/../rae_dit_iad_full15. SEEDS="1 2" for the seeds.
#   PLAN=draem  exact DRAEM with the RAE DiT as restorer (DR_draem; DR_draem_lat adds
#               the latent term) on the 5 localization categories, scored with DRAEM_SCORES
#               at LOC_BLURS; results join results_dit_iad_loc/ next to J5 and J5_grid32.
#   PLAN=draemdec  PLAN=draem with the RAE decoder fine-tuned (DR_draem_dec,
#               DR_draem_lat_dec; decoder lr = 0.1 x DiT lr). With PLAN=draem's results
#               this completes latent term on/off x decoder frozen/fine-tuned; same
#               categories, scores, blurs and results_dit_iad_loc/.
#   PLAN=locpx  J5_pixel_head of PLAN=loc again, split over 3 GPUs: job 163739
#               stopped it on a device mismatch in the head's grad-norm (fixed); J5 and
#               J5_grid32 finished there and keep their results (same results_dit_iad_loc/)
#   PLAN=loc    localization ablation on the 5 MVTec AD categories where J5
#               localizes worst (metal_nut, tile, transistor, wood, cable; pixel AUROC
#               0.86-0.90): J5 retrained (seed 0, its checkpoints were deleted), J5 +
#               pixel head, J5 on a 32x32 grid (split over two GPUs). Every checkpoint
#               is scored with LOC_SCORES at blur sigmas LOC_BLURS before it is deleted:
#               oracles, shift TTA, guided filter, decoder difference, fusions, pixel
#               head. Results in results_dit_iad_loc/.
#   PLAN=loco   MVTec LOCO AD (5 categories, LOCO_ROOT): J5 (split over two GPUs), A,
#               J3 and the frozen-token kNN control. Results in results_dit_iad_loco/,
#               checkpoints in CKPT_ROOT/../rae_dit_iad_loco: never mixed with MVTec AD.
#   PLAN=full   job 159148: J5 and K5 at seed 0 on the 13 MVTec categories not run yet
#               (carpet + screw are kept), each arm split over two GPUs; KEEP_RESULTS=1
#               so the workers add to the arm's existing results.csv
#   PLAN=seeds  job 158993: J5 and K5 at seeds 1 and 2 (carpet + screw, lr 2e-5): do they
#               beat A (0.933 +- 0.009 over 3 seeds) beyond seed noise?
#   PLAN=samelr job 158355: A@2, J, J3, K5: the latent arms job 156032 finished at lr 1e-4,
#               rerun at 2e-5 so every latent arm shares one lr (carpet + screw)
#   PLAN=retry  job 158158: only the 7 arms job 156032 stopped on the non-finite guard
#               (A seeds 0-1, J2, J4, J5, K, K2), at lr 2e-5. Its finished arms keep
#               their results in place (each arm writes only to its own <exp_id>/).
#   PLAN=all    every experiment so far, one DiT per category (SCOPE,
#               default per_category): A (seeds 0-2), B-G, J, K, the 3 noise
#               ablations, J2, K2, J3-J5, K5 = 20 runs. Most informative first in
#               each queue, so a job cut short still has the key arms.
#   PLAN=structured J3 J4 J5 K5 (+ A, J2)
#   PLAN=next   job 153649: J2, K2 (sigma ~ U(0.5, 1.5)) and A at seeds 1 and 2
#   PLAN=matrix the full A-K matrix + noise ablations of job 152776
# MVTec categories: one texture (carpet) + one object (screw) by default
export CATS=${CATS:-"carpet screw"}
PLAN=${PLAN:-ad2}
# localization ablation (PLAN=loc): every spec is one row per blur sigma, from shared
# DiT passes (iad/infer.py score_maps). Specs a checkpoint cannot compute (pxhead
# without a pixel head) are skipped with a message.
LOC_SCORES=${LOC_SCORES:-"latent_cos,disc,pixel,dec_diff,fuse_dec,fuse_pixel,fuse_disc,oracle16,oracle32,oracle16+gf,latent_cos+s4,latent_cos+s16,disc+s4,disc+s16,fuse_dec+s4,latent_cos+gf,disc+gf,fuse_dec+gf,disc+s4+gf,pxhead,pxhead+s4"}
LOC_BLURS=${LOC_BLURS:-"0,1,2,4,8"}
# MVTec AD 2 (PLAN=ad2): the winners of PLAN=loc (latent_cos for images; fuse_disc, disc,
# disc+gf for maps), dec_diff as their ingredient, and the oracles as the resolution ceiling
AD2_SCORES=${AD2_SCORES:-"latent_cos,disc,dec_diff,fuse_disc,disc+gf,fuse_disc+gf,oracle16,oracle32"}
AD2_BLURS=${AD2_BLURS:-"0,2,4,8"}
# exact DRAEM (PLAN=draem): the U-Net's map, and the restoration read the usual ways
DRAEM_SCORES=${DRAEM_SCORES:-"draem,draem+gf,latent_cos,pixel,dec_diff,oracle16"}
# full MVTec AD (PLAN=full15): the AD 2 set (the PLAN=loc winners + oracles)
FULL15_SCORES=${FULL15_SCORES:-$AD2_SCORES}
FULL15_BLURS=${FULL15_BLURS:-"0,2,4,8"}
# the closing test (PLAN=closing): generative evaluation of the flow-matching arm
CLOSING_GEN_SCORES=${CLOSING_GEN_SCORES:-"latent_cos,dec_diff,fm"}
CLOSING_MODES=${CLOSING_MODES:-"single,multi,ode"}
CLOSING_T=${CLOSING_T:-"0.3,0.5,0.7"}
CLOSING_FM_T=${CLOSING_FM_T:-"0.1,0.3,0.5,0.7,0.9"}
CLOSING_REPEATS=${CLOSING_REPEATS:-4}
CLOSING_RES_SCORES=${CLOSING_RES_SCORES:-"latent_cos,disc,fuse_disc"}
CLOSING_BLURS=${CLOSING_BLURS:-"0,2,4,8"}
# the closing-test confirmation (PLAN=confirm): one evaluation setting for every queue
CONFIRM_SCORES=${CONFIRM_SCORES:-"latent_cos,fm"}
CONFIRM_MODES=${CONFIRM_MODES:-"single,multi"}
CONFIRM_T=${CONFIRM_T:-"0.5,0.7"}
CONFIRM_FM_T=${CONFIRM_FM_T:-"0.1,0.3,0.5,0.7,0.9"}
CONFIRM_REPEATS=${CONFIRM_REPEATS:-4}
CONFIRM_BLURS=${CONFIRM_BLURS:-"0,2,4,8"}
AD2_ROOT=${AD2_ROOT:-/po1/rakhimov/datasets/mvtec_ad_2/mvtec_ad_2}
# QENV[i] (optional): "VAR=value ..." exported in worker i only, so one job can mix
# datasets / result folders (PLAN=stab). Values must not contain spaces.
QENV=()
case "$PLAN" in
  closing)    C1="bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut"
              C2="pill,screw,tile,toothbrush,transistor,wood,zipper"
              GEN=${CLOSING_GEN:-A_guard}
              QUEUES=("$GEN:$C1 A_scratch_lr1e4:$C1" "$GEN:$C2 A_scratch_lr1e4:$C2"
                      "J5_scratch:$C1 J5_scratch_lr1e4:$C1" "J5_scratch:$C2 J5_scratch_lr1e4:$C2")
              GENENV="SCORES=$CLOSING_GEN_SCORES MODES=$CLOSING_MODES T_VALUES=$CLOSING_T"
              GENENV="$GENENV FM_T=$CLOSING_FM_T REPEATS=$CLOSING_REPEATS BLUR_SWEEP=$CLOSING_BLURS"
              RESENV="SCORES=$CLOSING_RES_SCORES BLUR_SWEEP=$CLOSING_BLURS"
              QENV=("$GENENV" "$GENENV" "$RESENV" "$RESENV")
              export OUT=${OUT_CLOSING:-$HERE/results_dit_iad_closing}
              export CKPT_ROOT=${CKPT_ROOT:-/po1/rakhimov/training/rae_dit_iad_closing}
              CATS="bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper"
              export KEEP_RESULTS=1 ;;
  confirm)    K1="bottle,cable,capsule,carpet"; K2="grid,hazelnut,leather,metal_nut"
              K3="pill,screw,tile,toothbrush"; K4="transistor,wood,zipper"
              ARMS=("A_scratch_lr1e4@1" "A_scratch_lr1e4@2" "A_pretrained_lr1e4@0")
              QUEUES=()
              for K in "$K1" "$K2" "$K3" "$K4"; do   # each GPU: all three runs on its categories
                Q=""; for a in "${ARMS[@]}"; do Q="$Q $a:$K"; done; QUEUES+=("${Q# }")
              done
              export SCORES=$CONFIRM_SCORES MODES=$CONFIRM_MODES T_VALUES=$CONFIRM_T
              export FM_T=$CONFIRM_FM_T REPEATS=$CONFIRM_REPEATS BLUR_SWEEP=$CONFIRM_BLURS
              export OUT=${OUT_CLOSING:-$HERE/results_dit_iad_closing}
              export CKPT_ROOT=${CKPT_ROOT:-/po1/rakhimov/training/rae_dit_iad_closing}
              CATS="bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper"
              export KEEP_RESULTS=1 ;;
  multiclass) # run_dit_iad.sh trains a scope: joint config once on all CATS and evaluates
              # every category from joint_best.pt; the queue entries carry no :CATS
              QUEUES=("A_scratch_joint@0" "A_scratch_joint@1" "A_scratch_joint_long@0"
                      "knn_unified J5_scratch_joint@0")
              AENV="SCORES=$CONFIRM_SCORES MODES=$CONFIRM_MODES T_VALUES=$CONFIRM_T"
              AENV="$AENV FM_T=$CONFIRM_FM_T REPEATS=$CONFIRM_REPEATS BLUR_SWEEP=$CONFIRM_BLURS"
              RESENV="SCORES=$CLOSING_RES_SCORES BLUR_SWEEP=$CLOSING_BLURS"
              QENV=("$AENV" "$AENV" "$AENV" "$RESENV")
              export OUT=${OUT_MULTICLASS:-$HERE/results_dit_iad_multiclass}
              export CKPT_ROOT=${CKPT_ROOT:-/po1/rakhimov/training/rae_dit_iad_multiclass}
              CATS="bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper"
              export KEEP_RESULTS=1 ;;
  stab)       QUEUES=("J5_grid32_guard:fruit_jelly" "J5_grid32_lr1e5:fruit_jelly"
                      "DR_draem_guard:transistor" "J5_grid32_lr1e5:transistor,cable")
              AD2ENV="MVTEC_ROOT=$AD2_ROOT OUT=${OUT_AD2:-$HERE/results_dit_iad_ad2}"
              AD2ENV="$AD2ENV CKPT_ROOT=${CKPT_ROOT_AD2:-/po1/rakhimov/training/rae_dit_iad_ad2}"
              AD2ENV="$AD2ENV SCORES=$AD2_SCORES BLUR_SWEEP=$AD2_BLURS"
              QENV=("$AD2ENV" "$AD2ENV"
                    "SCORES=$DRAEM_SCORES BLUR_SWEEP=$LOC_BLURS"
                    "SCORES=$AD2_SCORES BLUR_SWEEP=$LOC_BLURS")
              export OUT=${OUT_LOC:-$HERE/results_dit_iad_loc}
              CATS="transistor cable"
              export KEEP_RESULTS=1 ;;
  mcrerun)    # PLAN=multiclass's A queues + the 4 missing PLAN=dropflow runs. The plan-level OUT /
              # CKPT_ROOT are the multiclass ones; GPU 3 overrides them (and its eval settings) per
              # worker. FM_T is not set anywhere (the dropflow eval has no fm score, empty = skipped).
              QUEUES=("A_scratch_joint@0" "A_scratch_joint@1" "A_scratch_joint_long@0"
                      "A_dropflow_scratch@0:carpet,grid,hazelnut A_dropflow_scratch@1:transistor")
              AENV="SCORES=$CONFIRM_SCORES MODES=$CONFIRM_MODES T_VALUES=$CONFIRM_T"
              AENV="$AENV FM_T=$CONFIRM_FM_T REPEATS=$CONFIRM_REPEATS BLUR_SWEEP=$CONFIRM_BLURS"
              DFENV="SCORES=latent_cos MODES=single,multi,clean T_VALUES=0.2,0.5,0.7,0.9"
              DFENV="$DFENV REPEATS=4 BLUR_SWEEP=0,2,4,8 DROP_UNITS=element,token"
              DFENV="$DFENV OUT=${OUT_DROPFLOW:-$HERE/results_dit_iad_dropflow}"
              DFENV="$DFENV CKPT_ROOT=${CKPT_ROOT_DROPFLOW:-/po1/rakhimov/training/rae_dit_iad_dropflow}"
              QENV=("$AENV" "$AENV" "$AENV" "$DFENV")
              export OUT=${OUT_MULTICLASS:-$HERE/results_dit_iad_multiclass}
              export CKPT_ROOT=${CKPT_ROOT:-/po1/rakhimov/training/rae_dit_iad_multiclass}
              CATS="bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper"
              export KEEP_RESULTS=1 ;;
  full15)     ARM=${FULL15_ARM:-J5_grid32_guard}
              KNN=""; [[ " $SEEDS " == *" 0 "* ]] && KNN=" knn"  # kNN has no seed
              QUEUES=("$ARM:bottle,cable,capsule,carpet" "$ARM:grid,hazelnut,leather,metal_nut"
                      "$ARM:pill,screw,tile,toothbrush" "$ARM:transistor,wood,zipper$KNN")
              export OUT=${OUT_FULL15:-$HERE/results_dit_iad_full15}
              export CKPT_ROOT=${CKPT_ROOT:-/po1/rakhimov/training/rae_dit_iad_full15}
              CATS="bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper"
              export SCORES=$FULL15_SCORES BLUR_SWEEP=$FULL15_BLURS
              export KEEP_RESULTS=1 ;;
  draem)      QUEUES=("DR_draem:metal_nut,tile,transistor" "DR_draem:wood,cable"
                      "DR_draem_lat:metal_nut,tile,transistor" "DR_draem_lat:wood,cable")
              export OUT=${OUT_LOC:-$HERE/results_dit_iad_loc}
              CATS="metal_nut tile transistor wood cable"
              export SCORES=$DRAEM_SCORES BLUR_SWEEP=$LOC_BLURS
              export KEEP_RESULTS=1 ;;
  draemdec)   QUEUES=("DR_draem_dec:metal_nut,tile,transistor" "DR_draem_dec:wood,cable"
                      "DR_draem_lat_dec:metal_nut,tile,transistor" "DR_draem_lat_dec:wood,cable")
              export OUT=${OUT_LOC:-$HERE/results_dit_iad_loc}
              CATS="metal_nut tile transistor wood cable"
              export SCORES=$DRAEM_SCORES BLUR_SWEEP=$LOC_BLURS
              export KEEP_RESULTS=1 ;;
  ad2)        QUEUES=("J5" "J5_grid32:can,fabric,fruit_jelly" "J5_grid32:rice,sheet_metal,vial"
                      "J5_grid32:wallplugs,walnuts knn")
              export MVTEC_ROOT=$AD2_ROOT
              export OUT=${OUT_AD2:-$HERE/results_dit_iad_ad2}
              export CKPT_ROOT=${CKPT_ROOT:-/po1/rakhimov/training/rae_dit_iad_ad2}
              CATS="can fabric fruit_jelly rice sheet_metal vial wallplugs walnuts"
              export SCORES=$AD2_SCORES BLUR_SWEEP=$AD2_BLURS
              export KEEP_RESULTS=1 ;;
  locpx)      QUEUES=("J5_pixel_head:metal_nut,tile" "J5_pixel_head:transistor,wood" "J5_pixel_head:cable")
              export OUT=${OUT_LOC:-$HERE/results_dit_iad_loc}
              CATS="metal_nut tile transistor wood cable"
              export SCORES=$LOC_SCORES BLUR_SWEEP=$LOC_BLURS
              export KEEP_RESULTS=1 ;;
  loc)        QUEUES=("J5" "J5_pixel_head" "J5_grid32:metal_nut,tile,transistor" "J5_grid32:wood,cable")
              export OUT=${OUT_LOC:-$HERE/results_dit_iad_loc}
              CATS="metal_nut tile transistor wood cable"
              export SCORES=$LOC_SCORES BLUR_SWEEP=$LOC_BLURS
              export KEEP_RESULTS=1 ;;
  loco)       QUEUES=("J5:breakfast_box,juice_bottle,pushpins" "J5:screw_bag,splicing_connectors" "A" "J3 knn")
              export MVTEC_ROOT=${LOCO_ROOT:-/po1/rakhimov/datasets/mvtec_loco}
              export OUT=${OUT_LOCO:-$HERE/results_dit_iad_loco}
              export CKPT_ROOT=${CKPT_ROOT:-/po1/rakhimov/training/rae_dit_iad_loco}
              CATS="breakfast_box juice_bottle pushpins screw_bag splicing_connectors"
              export KEEP_RESULTS=1 ;;
  full)       QUEUES=("J5:bottle,cable,capsule,grid,hazelnut,leather,metal_nut" "J5:pill,tile,toothbrush,transistor,wood,zipper" "K5:bottle,cable,capsule,grid,hazelnut,leather,metal_nut" "K5:pill,tile,toothbrush,transistor,wood,zipper")
              CATS="carpet screw bottle cable capsule grid hazelnut leather metal_nut pill tile toothbrush transistor wood zipper"
              export KEEP_RESULTS=1 ;;
  seeds)      QUEUES=("J5@1" "J5@2" "K5@1" "K5@2") ;;
  dropflow)   QUEUES=("A_dropflow_scratch@0:carpet,grid,hazelnut"
                      "A_dropflow_scratch@0:screw,transistor A_dropflow_scratch@1:carpet"
                      "A_dropflow_scratch@1:grid,hazelnut"
                      "A_dropflow_scratch@1:screw,transistor")
              export SCORES=latent_cos MODES=single,multi,clean T_VALUES=0.2,0.5,0.7,0.9
              export REPEATS=4 BLUR_SWEEP=0,2,4,8 DROP_UNITS=element,token
              export OUT=${OUT_DROPFLOW:-$HERE/results_dit_iad_dropflow}
              export CKPT_ROOT=${CKPT_ROOT:-/po1/rakhimov/training/rae_dit_iad_dropflow}
              CATS="carpet grid hazelnut screw transistor"
              export KEEP_RESULTS=1 ;;
  samelr)     QUEUES=("A@2" "J" "J3" "K5") ;;
  retry)      QUEUES=("A@0 J4" "A@1 J5" "K J2" "K2") ;;
  all)        QUEUES=("A J B C D"
                      "A@1 K E F G"
                      "A@2 J2 noise_sigma005 noise_sigma02 noise_mask_all"
                      "J3 J4 J5 K5 K2") ;;
  structured) QUEUES=("J3 A" "J4 J2" "J5" "K5") ;;
  next)       QUEUES=("J2" "K2" "A@1" "A@2") ;;
  matrix)     QUEUES=("A B noise_sigma005" "C D noise_sigma02" "E F noise_mask_all" "G J K") ;;
  *) echo "unknown PLAN '$PLAN' (ad2 | closing | confirm | multiclass | mcrerun | dropflow | stab | full15 | draem | draemdec | locpx | loc | loco | full | seeds | samelr | retry | all | structured | next | matrix)"; exit 1 ;;
esac

# ---- conda env: use it if complete, otherwise create / complete it -----------
CUDA_TAG=${CUDA_TAG:-pypi}   # torch 2.8.0 source: pypi (bundles CUDA 12.8) | cu126 | cu128 | cu129
REQUIRED_IMPORTS="torch torchvision timm einops transformers omegaconf torchdiffeq sklearn scipy pandas yaml PIL pytest"

env_exists() { conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; }

env_missing_imports() {   # prints what is missing from the active env; empty = complete
  python - $REQUIRED_IMPORTS <<'PYCHECK'
import importlib, sys
missing = []
for m in sys.argv[1:]:
    try:
        importlib.import_module(m)
    except Exception:
        missing.append(m)
if "torch" not in missing:
    import torch
    if not torch.__version__.startswith("2.8"):
        missing.append(f"torch==2.8(found:{torch.__version__})")
print(" ".join(missing))
PYCHECK
}

install_env() {   # rae_fidelity/run_cluster.sh recipe: dedicated env, python 3.10, torch 2.8.0
  if [ "$ENV_NAME" = "base" ]; then
    echo "refusing to install into conda base (an old torch there breaks torchvision)"; return 1
  fi
  for h in pypi.org files.pythonhosted.org; do
    if ! getent hosts "$h" >/dev/null; then
      echo "no internet on $(hostname) (cannot resolve $h). Build the env once on the login node:"
      echo "  cd $HERE && bash slurm_dit_iad.sh --setup-env"
      return 1
    fi
  done
  [ -f "$RAE_ROOT/requirements.txt" ] || {
    echo "missing $RAE_ROOT/requirements.txt (is the RAE repo cloned there? set RAE_ROOT)"; return 1; }
  env_exists || conda create -n "$ENV_NAME" python=3.10 -y || return 1
  conda activate "$ENV_NAME" || return 1
  python -m pip install -q uv || return 1
  if ! python -c "import torch, sys; sys.exit(0 if torch.__version__.startswith('2.8') else 1)" 2>/dev/null; then
    if [ "$CUDA_TAG" != "pypi" ] && getent hosts download.pytorch.org >/dev/null; then
      uv pip install torch==2.8.0 torchvision==0.23.0 \
        --index-url "https://download.pytorch.org/whl/$CUDA_TAG" || return 1
    else
      uv pip install torch==2.8.0 torchvision==0.23.0 || return 1   # PyPI wheel bundles CUDA 12.8
    fi
  fi
  uv pip install -r "$RAE_ROOT/requirements.txt" || return 1
  uv pip install huggingface_hub diffusers scikit-image scikit-learn pandas scipy matplotlib \
    tabulate pytest pyyaml || return 1
}

ensure_env() {
  if env_exists; then
    conda activate "$ENV_NAME" || return 1
    MISSING=$(env_missing_imports)
    if [ -z "$MISSING" ]; then echo "conda env '$ENV_NAME' ready"; return 0; fi
    if [ "$ENV_NAME" != "rae" ] && [ -z "${ALLOW_ENV_INSTALL:-}" ]; then
      echo "env '$ENV_NAME' is missing: $MISSING"
      echo "not installing into a non-project env automatically (ALLOW_ENV_INSTALL=1 to allow)"
      return 1
    fi
    echo "env '$ENV_NAME' is missing: $MISSING -> installing"
  else
    echo "conda env '$ENV_NAME' not found -> creating it (python 3.10, torch 2.8.0; ~5-15 min)"
  fi
  # one setup at a time, even if several jobs start together
  local rc
  if command -v flock >/dev/null; then
    exec 9>"$HOME/.rae_env_setup_${ENV_NAME}.lock"; flock 9
    install_env; rc=$?
    flock -u 9; exec 9>&-
  else
    install_env; rc=$?
  fi
  [ "$rc" -eq 0 ] || return 1
  conda activate "$ENV_NAME" || return 1
  MISSING=$(env_missing_imports)
  if [ -n "$MISSING" ]; then echo "env '$ENV_NAME' still missing: $MISSING"; return 1; fi
  echo "conda env '$ENV_NAME' ready"
}

# ---- official RAE code + weights ---------------------------------------------
RAE_COMMIT=${RAE_COMMIT:-a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041}   # the commit the project used
RAE_FILES=(   # what the configs load (rae_config + rae_config_overrides)
  "decoders/dinov2/wReg_base/ViTXL_n08/model.pt"
  "stats/dinov2/wReg_base/imagenet1k/stat.pt"
  "DiTs/Dinov2/wReg_base/ImageNet256/DiTDH-XL/stage2_model.pt"
)

with_lock() {   # one setup at a time, even if several jobs start together
  if command -v flock >/dev/null; then
    ( flock 9; "$@" ) 9>"$HOME/.rae_industrial_setup.lock"
  else
    "$@"
  fi
}

ensure_rae() {
  [ -f "$RAE_ROOT/requirements.txt" ] && return 0
  if [ -d "$RAE_ROOT" ] && [ -n "$(ls -A "$RAE_ROOT" 2>/dev/null)" ]; then
    echo "$RAE_ROOT exists and is not empty, but has no requirements.txt; fix it or set RAE_ROOT"
    return 1
  fi
  getent hosts github.com >/dev/null || {
    echo "no internet on $(hostname) to clone RAE; run on the login node: bash slurm_dit_iad.sh --setup-env"
    return 1; }
  echo "cloning the official RAE repo (bytetriper/RAE @ ${RAE_COMMIT:0:7}) into $RAE_ROOT"
  rmdir "$RAE_ROOT" 2>/dev/null   # the empty placeholder left by the gitlink
  git clone -q https://github.com/bytetriper/RAE.git "$RAE_ROOT" &&
    git -C "$RAE_ROOT" checkout -q "$RAE_COMMIT"
}

ensure_weights() {   # needs the env active (huggingface_hub)
  local missing=() f
  for f in "${RAE_FILES[@]}"; do [ -f "$RAE_ROOT/models/$f" ] || missing+=("$f"); done
  if [ "${#missing[@]}" -gt 0 ]; then
    echo "downloading RAE checkpoints from nyu-visionx/RAE-collections (${#missing[@]} files, a few GB)"
  fi
  python - "$RAE_ROOT/models" "${missing[@]}" <<'PYDL'
import sys
from huggingface_hub import hf_hub_download, snapshot_download
dest, files = sys.argv[1], sys.argv[2:]
for f in files:
    print("  ", f, flush=True)
    hf_hub_download("nyu-visionx/RAE-collections", f, local_dir=dest)
enc = "facebook/dinov2-with-registers-base"   # loaded by the RAE encoder at run time
try:
    snapshot_download(enc, local_files_only=True)
except Exception:
    print("   caching encoder", enc, flush=True)
    snapshot_download(enc)
PYDL
  for f in "${RAE_FILES[@]}"; do
    [ -f "$RAE_ROOT/models/$f" ] || { echo "still missing: $RAE_ROOT/models/$f"; return 1; }
  done
  echo "RAE weights ready under $RAE_ROOT/models"
}

with_lock ensure_rae || { echo "RAE code setup failed; nothing was run"; exit 1; }
source "$CONDA_SH" || { echo "cannot source conda from $CONDA_SH (set CONDA_SH)"; exit 1; }
set +u   # conda's activation scripts can reference unset variables
ensure_env || { echo "environment setup failed; nothing was run"; exit 1; }
with_lock ensure_weights || { echo "RAE weights setup failed; nothing was run"; exit 1; }

# ---- heavy files: checkpoints outside the repo, deleted after evaluation ---------
export CKPT_ROOT=${CKPT_ROOT:-/po1/rakhimov/training/rae_dit_iad}
export KEEP_CKPT=${KEEP_CKPT:-0}
mkdir -p "$CKPT_ROOT" && [ -w "$CKPT_ROOT" ] \
  || { echo "cannot write checkpoints to $CKPT_ROOT (set CKPT_ROOT)"; exit 1; }
echo "checkpoints: $CKPT_ROOT (KEEP_CKPT=$KEEP_CKPT: $([ "$KEEP_CKPT" = 0 ] \
  && echo 'deleted after each evaluation' || echo kept))"

# A full disk can truncate a checkpoint silently, hours into a run: refuse to start without room
# for the biggest checkpoint writes. Per-worker QENV entries may set their own CKPT_ROOT.
MIN_FREE_GB=${MIN_FREE_GB:-60}
ROOTS=("$CKPT_ROOT")
for q in "${QENV[@]:-}"; do
  for kv in $q; do
    [[ "$kv" == CKPT_ROOT=* && " ${ROOTS[*]} " != *" ${kv#CKPT_ROOT=} "* ]] && ROOTS+=("${kv#CKPT_ROOT=}")
  done
done
for r in "${ROOTS[@]}"; do
  mkdir -p "$r" || { echo "cannot create checkpoint root $r"; exit 1; }
  FREE_GB=$(df -Pk "$r" | awk 'NR==2 {printf "%d", $4 / 1048576}')
  if [ -z "$FREE_GB" ] || [ "$FREE_GB" -lt "$MIN_FREE_GB" ]; then
    echo "only ${FREE_GB:-?} GB free under $r, need at least $MIN_FREE_GB GB (MIN_FREE_GB); nothing was run"
    exit 1
  fi
  echo "free space under $r: $FREE_GB GB (need $MIN_FREE_GB GB)"
done

# ---- DTD textures (noise.kind dtd / mix: J4, J5, K5) ------------------------------
# latent_draem's download folder by default (already there if latent_draem ran).
if [ -z "${DTD_ROOT:-}" ]; then
  DTD_ROOT=$(cd "$HERE/.." && pwd)/latent_draem/data/dtd
  # not there yet: download to the heavy-files area instead of the repo
  [ -n "$(find "$DTD_ROOT" -type f -name '*.jpg' -print -quit 2>/dev/null)" ] \
    || DTD_ROOT=/po1/rakhimov/training/dtd
fi
export DTD_ROOT
ensure_dtd() {   # needs the env active (torchvision); downloads ~600 MB once
  # run inside latent_draem/: from the repo root `latent_draem` is the folder (a
  # namespace package), not latent_draem.py, and the import fails
  mkdir -p "$DTD_ROOT"
  ( cd "$HERE/../latent_draem" && python - "$DTD_ROOT" <<'PYDTD'
import sys
from pathlib import Path
from latent_draem import get_dtd_images
root = Path(sys.argv[1])
try:
    n = len(get_dtd_images(root))
except Exception as exc:  # e.g. no network on the node: say so, not just "failed"
    print(f"DTD download/check under {root} failed: {type(exc).__name__}: {exc}")
    sys.exit(1)
print(f"DTD ready under {root}: {n} images")
sys.exit(0 if n else 1)
PYDTD
  )
}
if [[ " ${QUEUES[*]} " =~ [[:space:]](J4|J5|K5|J5_[a-z0-9_]+|DR_[a-z0-9_]+)(@[0-9]+)?(:[^[:space:]]*)?[[:space:]] ]]; then
  with_lock ensure_dtd || { echo "DTD setup failed (set DTD_ROOT); nothing was run"; exit 1; }
fi
set -u
if [ "${1:-}" = "--setup-env" ]; then
  echo "RAE code, weights and env '$ENV_NAME' are ready. Submit with:  sbatch slurm_dit_iad.sh"; exit 0
fi
cd "$HERE"
for i in "${!QUEUES[@]}"; do  # every queue's categories under that queue's dataset root
  root=$MVTEC_ROOT
  for kv in ${QENV[$i]:-}; do [[ "$kv" == MVTEC_ROOT=* ]] && root=${kv#MVTEC_ROOT=}; done
  for item in ${QUEUES[$i]}; do
    cats=$CATS
    [[ "$item" == *:* ]] && cats=${item#*:} && cats=${cats//,/ }
    for c in $cats; do
      [ -d "$root/$c/train/good" ] || {
        echo "category '$c' ($item) not found under $root (set MVTEC_ROOT / AD2_ROOT)"; exit 1; }
    done
  done
done
if [ "$PLAN" = ad2 ]; then  # layout + masks check before any GPU time is spent
  python - "$MVTEC_ROOT" $CATS <<'PYAD2' || { echo "MVTec AD 2 layout check failed; nothing was run"; exit 1; }
import sys
from pathlib import Path
from iad import datasets as D
root = Path(sys.argv[1])
for cat in sys.argv[2:]:
    if not D.is_ad2(root, cat):
        sys.exit(f"{cat}: no {D.AD2_TEST}/ under {root}")
    tr, va, te = D.split(root, cat)
    bad = sum(d != "good" for _p, d, _m in te)
    print(f"AD2 {cat}: train {len(tr)}  val {len(va)}  test_public {len(te)} ({bad} bad)")
    if not tr or not bad or bad == len(te):
        sys.exit(f"{cat}: empty train split or test_public without both good and bad images")
PYAD2
fi
mkdir -p "$OUT/logs"
echo "job $SLURM_JOB_ID on $(hostname)  env=$ENV_NAME  out=$OUT  seeds=$SEEDS  cats=$CATS"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

# ---- unit tests first (CPU, ~1 min): don't burn GPU hours on a broken build ---
if [ -z "${SKIP_TESTS:-}" ]; then
  if python -c "import pytest" 2>/dev/null; then
    python -m pytest tests/test_iad.py tests/test_datasets.py -q -p no:cacheprovider || {
      echo "unit tests failed; aborting (SKIP_TESTS=1 to override)"; exit 1; }
  else
    echo "pytest not installed in $ENV_NAME; skipping unit tests"
  fi
fi

# SLURM gives the job specific GPUs (e.g. CUDA_VISIBLE_DEVICES=2,3,5,6):
# worker i must use the i-th of those, not physical GPU i.
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
if [ "${#GPUS[@]}" -lt "${#QUEUES[@]}" ]; then
  echo "need ${#QUEUES[@]} GPUs, got ${#GPUS[@]} (${CUDA_VISIBLE_DEVICES:-unset})"; exit 1
fi

PIDS=()
for i in "${!QUEUES[@]}"; do
  (
    export CUDA_VISIBLE_DEVICES="${GPUS[$i]}"
    # shellcheck disable=SC2163,SC2086
    [ -n "${QENV[$i]:-}" ] && export ${QENV[$i]} && mkdir -p "$OUT"
    for item in ${QUEUES[$i]}; do  # one exp at a time, so one failure doesn't stop the queue
      spec=${item%%:*}                  # EXP[@SEED]
      cats=$CATS
      [[ "$item" == *:* ]] && cats=${item#*:} && cats=${cats//,/ }
      exp=${spec%@*}
      seeds=$SEEDS
      [[ "$spec" == *@* ]] && seeds=${spec#*@}
      if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $exp "* && " $ONLY " != *" $item "* ]]; then
        continue
      fi
      echo "[gpu ${GPUS[$i]}] start $item $(date +%T)"
      if EXPT="$exp" SEEDS="$seeds" CATS="$cats" bash "$HERE/run_dit_iad.sh"; then
        echo "[gpu ${GPUS[$i]}] done  $item $(date +%T)"
      else
        echo "[gpu ${GPUS[$i]}] FAILED $item $(date +%T)"
      fi
    done
  ) > "$OUT/logs/gpu${i}_${SLURM_JOB_ID:-local}.log" 2>&1 &
  PIDS+=($!)
  echo "worker $i -> GPU ${GPUS[$i]}: ${QUEUES[$i]}  (log: $OUT/logs/gpu${i}_${SLURM_JOB_ID:-local}.log)"
done

wait "${PIDS[@]}"
echo "=== summary ==="
grep -h "done\|FAILED\|non-finite gradients:" "$OUT"/logs/gpu*_"${SLURM_JOB_ID:-local}".log
grep -qh "FAILED" "$OUT"/logs/gpu*_"${SLURM_JOB_ID:-local}".log && STATUS=1 || STATUS=0
if [ "$STATUS" -ne 0 ]; then
  echo "=== last lines before each failure ==="
  for f in "$OUT"/logs/gpu*_"${SLURM_JOB_ID:-local}".log; do
    grep -B 8 "FAILED" "$f" | grep -v "^\[gpu .*\] \(start\|done\)" | head -40
  done
fi
echo "reports: $OUT/${SCOPE:-per_category}/seed*/<exp_id>/report.md (joint: $OUT/seed*/)"
set +u; conda deactivate
exit $STATUS
