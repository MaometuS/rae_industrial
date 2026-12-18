# RAE-DiT for Industrial Anomaly Detection (IAD)

Trains the **original RAE DiT** (DiT-DH-XL, `bytetriper/RAE`) on MVTec AD
*normal* images as a **latent restorer** and evaluates reconstruction-based
anomaly detection. The default corruption is **SimpleNet-style** (small Gaussian
noise on a Perlin-masked subset of tokens); experiment A keeps the original
flow-matching objective on the original flow path as the single reference.

Nothing in the official RAE repo is modified; it is consumed as a library
(`../rae_fidelity/RAE`, commit `a4d18c4`), and MVTec loading / benchmark
metrics come from `../latent_draem/latent_draem.py`.

---

## 1. Experiments

| id | config | corruption | loss | decoder | compare with |
|----|--------|-----------|------|---------|--------------|
| **A** | `configs/A_flow_matching.yaml` | **flow path** | official flow matching (untouched `transport.training_losses`) | unused in training | reference: the original RAE objective; **A vs J** isolates the corruption |
| **B** | `configs/B_image_l1.yaml` | SimpleNet | image L1 through the decoder | frozen | the hinge: C–G and J each change one thing |
| **C** | `configs/C_image_l1_decfinetune.yaml` | SimpleNet | image L1 | **fine-tuned** (0.1 × lr) | B (decoder) |
| **D** | `configs/D_image_l1_latent.yaml` | SimpleNet | image L1 + λ·latent MSE (λ = 1) | frozen | B (latent term) |
| **E** | `configs/E_image_l1_latent_decfinetune.yaml` | SimpleNet | image L1 + λ·latent MSE | **fine-tuned** | D (decoder), C (latent term) |
| **F** | `configs/F_image_l1_adaptor.yaml` | SimpleNet | image L1 + **feature adaptor** | frozen | B (domain gap) |
| **G** | `configs/G_image_l1_adaptor_decfinetune.yaml` | SimpleNet | image L1 + **feature adaptor** | **fine-tuned** | C (domain gap) |
| **J** | `configs/J_latent_simplenet_nodecoder.yaml` | SimpleNet | **latent MSE only** | **dropped** | D (decoder), A (corruption), latent_draem restorer, kNN |
| **K** | `configs/K_latent_simplenet_adaptor.yaml` | SimpleNet | latent MSE + **anchored feature adaptor** | **dropped** | J (adaptor), F (adaptor with a decoder) |
| **J2** | `configs/J2_latent_sigma05_15.yaml` | SimpleNet, **σ ~ U(0.5, 1.5)** | latent MSE | **dropped** | J (noise strength), A (flow path at the same test t_c = 0.5) |
| **K2** | `configs/K2_latent_adaptor_sigma05_15.yaml` | SimpleNet, **σ ~ U(0.5, 1.5)** | latent MSE + anchored adaptor | **dropped** | K, J2 |
| **J3** | `configs/J3_latent_swap.yaml` | **token swap**: shifted/flipped tokens of a batch member | latent MSE | **dropped** | J2 (Gaussian) |
| **J4** | `configs/J4_latent_dtd.yaml` | **DTD texture** pasted in pixel space, re-encoded (DRAEM) | latent MSE | **dropped** | J2 |
| **J5** | `configs/J5_latent_mix.yaml` | **mix**: Gaussian / swap / DTD per sample | latent MSE | **dropped** | J2, J3, J4 |
| **K5** | `configs/K5_latent_adaptor_mix.yaml` | mix, as J5 | latent MSE + anchored adaptor | **dropped** | J5, K2 |

Letters H and I were merged away: with SimpleNet as the default, "B with SimpleNet
noise" is B, and "image L1 + latent term" is D. The old flow-path hybrid
(L1 + 0.1·flow matching) is gone: on the SimpleNet path the flow-matching target
reduces to the latent MSE (see *Corruption* below), which D/E now use directly.

**Every arm is scored three ways** by the runner (`SCORES="pixel latent_cos disc"`): the
pixel map `|x − D(ẑ)|` after the decoder, the latent map `1 − cos(E(x), ẑ)` before it, and
DRAEM's learned segmentation map (`disc`, every arm but A — see *Discriminator* below).

Shared: encoder **always frozen** (and latents pre-cached — exact, since the
encoder never updates), official AdamW hyperparameters (lr 2e-4, betas
(0.9, 0.95), wd 0), official linear warmup/decay scheduler, official EMA
(0.9995), grad clip 1.0, class conditioning via the official CFG **null label**
(1000) because MVTec has no ImageNet label (a no-op w.r.t. the official label
dropout).

Noise ablations (train-time corruption, all on top of B):

| config | change vs B |
|--------|-------------|
| `noise_sigma005.yaml` | σ = 0.05 (default 0.1) |
| `noise_sigma02.yaml` | σ = 0.2 |
| `noise_mask_all.yaml` | `mask: all` — every token noised (SimpleNet exactly; no clean context) |

`SIGMA=<value>` overrides σ for any arm but A without a new config.

### Feature adaptor: is ImageNet→MVTec feature adaptation worth it? (F/G)

The encoder is frozen, so its latents carry an ImageNet inductive bias. F/G
insert a small trainable **feature adaptor** `A` between the frozen encoder and
the DiT/decoder; `A` defines the latent space both operate on:

```
x --encoder--> z0 --A--> z~0 --corruption--> z_t --DiT--> z^~ --decoder--> x^
```

Training and inference share that space, so no inverse of `A` is ever needed.
`A` is a **residual bottleneck with a zero-initialized head**
(`A(z) = z + h(z)`, `h ≡ 0` at init), hence *experiment F starts exactly at B*
(baseline loss equality is unit-tested) and the frozen decoder in F stays
in-distribution while `A` learns the domain correction; in G the decoder
co-adapts at `0.1 ×` DiT lr. Variants (`adaptor.type`):

| type | module | init | notes |
|------|--------|------|-------|
| `simplenet` (default) | `Linear → BatchNorm → LeakyReLU → Linear` per token | identity | SimpleNet's Feature Adaptor (CVPR 2023) |
| `mlp` | `LayerNorm → Linear → GELU → Linear` | identity | feature-translator style |
| `linear` / `conv1x1` | single linear map / 1×1 conv | identity | learned rotation/scale |
| `affine` | per-channel scale + bias | identity **or** `train_stats` | `train_stats` = `(z − μ)/σ` with μ,σ fit on the MVTec **train split** — the training-free statistic alignment of PatchCore/PaDiM/FeaNorm-style pipelines (`trainable: false` keeps it purely statistical) |

Note: PatchCore itself learns no adaptor (it adapts by greedy-coreset
subsampling of nominal features + nearest-neighbour scoring); that mechanism is
not applicable to a decoder-based pipeline, so `affine` + `train_stats` is the
closest analogue. Other knobs: `rank` (bottleneck = `latent_dim // rank`),
`norm` (`batch|layer|none`), `leaky_slope`, `dropout`, `trainable`;
`--adaptor <type>` / `--adaptor-rank` override per run and `ADAPTOR=mlp ... bash
run_dit_iad.sh` (or any preset) does the same for the whole matrix. The adaptor
is EMA'd with the same decay as the DiT and stored in the checkpoints, so `eval`
reconstructs it automatically from the checkpoint's own config.

### Corruption: SimpleNet-style by default, flow path only in A

**Flow path (A only).** The original RAE corruption mixes noise into *every*
token and shrinks the clean signal: `z_t = (1−t)·z₀ + t·ε`, with t drawn from the
official warped logit-normal (median t ≈ 0.87, only ~2.6% of draws below 0.5). The
DiT learns the velocity `v* = ε − z₀` along that straight data→noise line, i.e.
to *generate* a whole latent from mostly noise. At test time A corrupts at t = 0.5
with per-image seeded ε and jumps back in one step, `ẑ = z_t − t·v`.

**SimpleNet-style (default, B–J; `corruption: simplenet`, `iad/core.py`).** Small
i.i.d. Gaussian noise (SimpleNet's idea) on a DRAEM-style Perlin token mask only:

```
train:  m  = Perlin blob at 256 px, avg-pooled to 16×16   (p_clean = 0.2 → m = 0)
        z_in = z₀ + m · σ · ε,        σ = 0.1 (normalized-latent units)
        ẑ   = z_in − t_c · v_θ(z_in, t_c),   t_c = σ / (1 + σ)
        B/C/F/G:  L = ‖D(ẑ) − x‖₁ / 3HW
        D/E:      L = ‖D(ẑ) − x‖₁ / 3HW + λ · Σ_p w_p‖ẑ_p − z₀_p‖² / Σ_p w_p,   w = 1 + 4m,  λ = 1
        J:        L = Σ_p w_p‖ẑ_p − z₀_p‖² / Σ_p w_p                          (no decoder)
test:   z_in = E(x)  (no noise: the real defect is the corruption); mode = single
```

* Untouched tokens stay exactly clean and the signal is not shrunk, so the DiT must
  judge corrupted tokens against their clean context ("replace what does not
  fit"): a *restorer*, not a generator — the mechanism of `latent_draem`'s
  `latent_noise` restorer.
* σ is small so corrupted tokens cannot be spotted by norm alone (σ = 0.1 adds ~1%
  to a token's squared norm; `latent_noise` used σ ∈ [0.5, 1.5]). SimpleNet's own
  σ = 0.015 lives in its adapted WideResNet feature scale and does not transfer
  1:1, hence the σ ablations.
* **Why flow matching and the hybrid do not exist on this path.** There is no
  data→noise line, so "velocity along the path" is undefined. The output that makes
  `ẑ = z₀` exactly is `v* = (z_in − z₀)/t_c`, and `‖v − v*‖² = ‖ẑ − z₀‖² / t_c²`:
  flow matching collapses to the latent MSE (J's loss, D/E's extra term). The code
  therefore refuses `flow_matching`/`hybrid` with `corruption: simplenet`.
* **A vs J.** A's flow-matching loss is also a latent-space loss
  (`‖v − v*‖² = ‖ẑ − z₀‖² / t²` on the flow path) and A never trains through the
  decoder, so A and J differ essentially in the corruption. Compare them on the
  `latent_cos` score.
* `ode`/`multi` do not apply to SimpleNet arms (no test-time noise); eval uses the
  checkpoint's σ unless `--t` is given.

### Decoder-free: the DiT as a latent restorer (J) and latent scoring

The DINOv2-B RAE decoder reconstructs normal MVTec images at PSNR ≈ 20 / SSIM ≈ 0.56
(`rae_fidelity`), so every pixel-space loss and map carries decoder error. J drops
the decoder from the loss (`loss: latent`) and is scored in latent space:

```
test:   z = E(x), ẑ = z − t_c·v_θ(z, t_c)
        map_p = 1 − cos(z_p, ẑ_p)   (latent_l2: mean_c(ẑ_p − z_p)²)
        16×16 token map → bilinear 256 px → Gaussian blur σ = 4 → usual metrics
```

* The decoder is offloaded to CPU while J trains and only used at eval (pixel score,
  viz grids).
* J is `latent_draem`'s `latent_noise` restorer + residual score with the
  pretrained DiT as the restorer. Bars: that restorer (0.972 image AUROC, one seed)
  and frozen-token kNN (0.969).
* Latent scoring is an eval option for **every** checkpoint (`--score latent_cos`);
  the runner scores all arms with `pixel` and `latent_cos`. Rows carry a `score`
  column; rows from before it count as `pixel`.
* A *plain* trainable adaptor is refused with `loss: latent`: nothing anchors the
  adapted space, so it could shrink it, inflate it past the noise, or map every token
  to one vector, and win the loss. `decoder_finetune` must be false.

### K: the decoder-free arm with an anchored feature adaptor

K is J plus the SimpleNet feature adaptor, made collapse-proof
(`iad.adaptor.AnchoredAdaptor`, `preserve_norm` + `inverse_head`):

```
z~   = A(z₀) · ‖z₀‖ / ‖A(z₀)‖            per token: norm preserved (no shrink / inflate)
z_in = z~ + m·σ·ε,   ẑ = z_in − t_c·v_θ(z_in, t_c)
L    = Σ_p w_p ‖ẑ_p − z~_p‖² / Σ_p w_p  +  λ_inv · mean ‖B(z~) − z₀‖²     λ_inv = 1
test: latent_cos 1 − cos(z~, ẑ) · disc head · pixel |x − D(B(ẑ))|
```

* `B` is a second residual bottleneck that must rebuild the encoder latent from the
  adapted one, so the adaptor may re-express the space but not discard information;
  it also maps restorations back to the decoder's space for the pixel score.
* `A` and `B` are zero-initialized residuals: step 0 of K is exactly J (unit test O).
* Remaining loophole: an invertible map can still squash some directions to tiny
  magnitudes (with `B` scaling them back), which both the restoration loss and the
  cosine score would then under-weight. The rank-192 bottleneck limits this; watch
  `loss_inv` and per-channel spread of `z~` if K behaves oddly.
* Resolution limit: latent maps have 16×16 token resolution, so defects smaller
  than a 16-px patch (screw) are averaged into their token.

### Discriminator: DRAEM's discriminative sub-network (every SimpleNet arm)

DRAEM trains two networks: the reconstructive one (here the DiT) and a
*discriminative* segmentation network that sees the corrupted input and the
reconstruction together and predicts where the synthetic anomaly was pasted. At test
time **its output, not the raw residual, is the anomaly map**: it learns which
differences are defects and which are ordinary reconstruction error. B–G, J and the
ablations carry it (`discriminator:` block, `iad/disc.py`), on the token grid:

```
logits = D([z_in, ẑ, z_in − ẑ, 1 − cos(z_in, ẑ)])     (latent_draem.Discriminator)
L_seg  = focal_bce(logits, m)      m = the SimpleNet token mask (soft coverage), γ = 2
score  = sigmoid(logits) → bilinear 256 px → blur σ = 4 → usual metrics   (--score disc)
```

* **It does not change any arm.** With `detach: true` (default) the head gets
  detached copies of `z_in` and `ẑ`, its own gradient clipping and an RNG-forked
  initialization, so the DiT's gradients are identical with and without it (unit
  test N). Its loss is logged as `seg` and kept out of `total`, so it cannot change
  which DiT checkpoint is selected as `best`. Every arm comparison stays valid; the
  head only adds a learned score on top. `detach: false` trains it jointly (DRAEM's
  own setting), which does change the DiT.
* EMA'd like the DiT and stored in the checkpoints; eval pairs the EMA head with the
  EMA DiT, exactly as validation does.
* A (flow path) has no synthetic-anomaly mask, so no head: `--score disc` is skipped
  for A with a message. In `noise_mask_all` the mask covers every token, so the head
  can only learn "this sample was corrupted" — expect it to be weak there.
* Resolution: token-level, like the latent scores. A pixel-level head on (image,
  decoded restoration) would be the full-resolution DRAEM variant.

## 2. Layout

```
rae_dit_iad/
├── iad/
│   ├── core.py       # corruption, time sampling, velocity→clean conversion, losses
│   ├── models.py     # official RAE/DiT/transport builders, freezing, optimizer
│   ├── adaptor.py    # feature adaptors after the frozen encoder (experiments F/G)
│   ├── disc.py       # DRAEM discriminative head on the token grid (SimpleNet arms)
│   ├── train.py      # training engine (EMA, official scheduler, checkpoint/resume)
│   └── infer.py      # single/multi/ode reconstruction, anomaly maps, viz grids
├── rae_dit_iad.py    # CLI: `train` and `eval` subcommands
├── configs/          # experiment + noise-ablation YAMLs
├── tests/test_iad.py # Tests A–I (+J memory, +K adaptor, +L SimpleNet, +M decoder-free, +N disc, +O anchor)
├── run_dit_iad.sh    # cluster runner (shared train + eval matrix engine)
├── run_dit_iad_default.sh    # preset: no memory optimizations (> 30 GB VRAM)
└── run_dit_iad_efficient.sh  # preset: all memory optimizations (24 GB VRAM)
```

### Core math (all derived from the official code, `iad/core.py`)

* Linear flow path (`transport/path.py::ICPlan`):
  `z_t = (1−t)·z_data + t·ε`, velocity target `v* = ε − z_data`.
* Clean-latent conversion (velocity parameterization):
  `ẑ = z_t − t·v` — exact at `v = v*`, and exactly one Euler step of the
  probability-flow ODE from `t` to `0`.
* SimpleNet corruption: `z_in = z₀ + m·σ·ε`, conditioning time `t_c = σ/(1+σ)`,
  `ẑ = z_in − t_c·v` (exact at `v* = (z_in − z₀)/t_c`). The `hybrid` loss
  (`L1 + λ·mean_flat((v − v*)²)` on one shared flow draw) still exists in the code
  but no config uses it any more.
* Experiment A does not use these paths for training: it calls the untouched
  official `Transport.training_losses` (unit test F proves the two are the
  same objective when the draw is shared).

## 3. Usage

Environment: cluster conda env `rae` (py3.10, torch 2.8.0); RAE weights under
`rae_fidelity/RAE/models/` (`hf download nyu-visionx/RAE-collections
--local-dir models`); MVTec at `$MVTEC_ROOT`.

```bash
# full matrix (pilot categories: carpet grid hazelnut screw transistor)
bash run_dit_iad_default.sh      # no memory optimizations (needs > 30 GB VRAM)
bash run_dit_iad_efficient.sh    # all memory optimizations (24 GB VRAM)

# both forward to run_dit_iad.sh (shared engine); every knob below still applies

# subset / smoke test
EXPT="A B" CATS="carpet" SEEDS="0" STEPS=500 bash run_dit_iad_efficient.sh

# adaptor ablation only (F vs B, G vs C), and a different adaptor family
EXPT="B F" bash run_dit_iad_efficient.sh
EXPT="G" ADAPTOR=mlp bash run_dit_iad_efficient.sh
# edit `adaptor:` in configs/F_*.yaml / G_*.yaml for other variants
# (type: affine + init: train_stats = PatchCore/FeaNorm-style statistics)

# 24 GB GPU, or force a preset explicitly
MEM=low bash run_dit_iad.sh      # activation recompute + CPU EMA
MEM=full bash run_dit_iad.sh     # no recompute, EMA on GPU (needs > 30 GB)

# large GPU: fastest settings (raise the micro-batch too if memory allows)
MEM=full BATCH=4 GRAD_ACCUM=2 bash run_dit_iad.sh

# eval-only, noise sweep over modes + levels (flow path: A only)
STAGE=eval EXPT="A" MODES="single,multi,ode" T_VALUES="0.1,0.3,0.5,0.7,0.9" \
  REPEATS=4 bash run_dit_iad.sh

# SimpleNet noise level for the SimpleNet arms, extra scoring without retraining
SIGMA=0.05 EXPT="B J" bash run_dit_iad.sh
STAGE=eval EXPT="A B J" SCORES="latent_l2" bash run_dit_iad.sh
```

Direct CLI:

```bash
python rae_dit_iad.py train --config configs/B_image_l1.yaml \
    --mvtec-root $MVTEC_ROOT --out results_dit_iad --categories carpet screw --seed 0

# experiment F with the adaptor swapped from the CLI (SimpleNet by default)
python rae_dit_iad.py train --config configs/F_image_l1_adaptor.yaml \
    --adaptor conv1x1 --adaptor-rank 8 \
    --mvtec-root $MVTEC_ROOT --out results_dit_iad --categories carpet screw --seed 0

python rae_dit_iad.py eval --config configs/B_image_l1.yaml \
    --mvtec-root $MVTEC_ROOT --out results_dit_iad --categories carpet screw \
    --mode single --t 0.5 --seed 0
```

Tests (A–I from the spec, plus J memory switches, K adaptor, L SimpleNet-style
corruption, M decoder-free loss and latent scoring, N discriminator, O anchored adaptor;
weight-independent, CPU):

```bash
pytest rae_dit_iad/tests/test_iad.py -v
```

`eval` reads the checkpoint's embedded config (provenance), so `--config` is
optional after training; checkpoints are EMA weights by default (the raw model
weights are also stored, `--ckpt-which` picks the checkpoint file, EMA usage
follows `training.use_ema`). For F/G the adaptor is rebuilt from that same
embedded config and its EMA weights are loaded, so training and inference always
agree on the latent space.

### GPU memory: two presets (same math, different hardware)

Measured on the cluster 4090: DiT-XL (~840 M params) + released decoder + EMA in
fp32 peaks at ≈22 GB *before* the first Adam state allocation, so even
micro-batch 2/accum 4 OOMs on 24 GB. The fixed cost dominates:

| item | fp32 size |
|---|---|
| DiT params + grads + Adam (m, v) | ≈ 4 × 3.36 GB |
| EMA copy of the DiT | 3.36 GB |
| frozen decoder (+ grads/Adam when fine-tuning) | 1.2 GB (+3.6 GB) |
| fp32 activations (2 × 256 tokens × 30 blocks) | ≈ 6 GB |

So memory is controlled by switches that **do not change the objective**, exposed
as two launch presets:

```bash
bash run_dit_iad_default.sh      # MEM=full: no recompute, EMA on GPU (> 30 GB)
bash run_dit_iad_efficient.sh    # MEM=low: recompute + EMA on CPU (24 GB)
MEM=full BATCH=4 GRAD_ACCUM=2 bash run_dit_iad.sh   # explicit, larger GPU
```

* `--grad-checkpoint / --no-grad-checkpoint` (`training.grad_checkpoint`,
  default `false`) — wraps every DiT block (and the decoder when it is being
  fine-tuned) in `torch.utils.checkpoint`, i.e. activations are **recomputed**
  in backward instead of stored. Identical forward values, ~30 % slower step,
  activation memory drops from ≈6 GB to ≈0.3 GB.
* `--ema-device {cuda,cpu}` (`training.ema_device`, default `cuda`) — `cpu`
  keeps the EMA copy off the GPU (saves 3.36 GB, identical decay math, only
  ~0.1 s/step of PCIe traffic; validation temporarily moves it back).
* `--batch-size` / `--grad-accum` (`BATCH` / `GRAD_ACCUM`) — micro-batch ×
  accumulation; configs default to 2 × 4 = effective batch 8, so optimizer,
  EMA and scheduler still see one update per 8 images.
* Autocast (`training.precision: bf16`) is available but **off**: it is a real
  numerical change and `MEM=low` already fits fp32.

With `MEM=low` the expected peaks are ≈15 GB (A), ≈16 GB (B/D), ≈19 GB (C/E);
`MEM=full` is the fastest setting for a 40–80 GB card (raise `BATCH` too, e.g.
`MEM=full BATCH=4 GRAD_ACCUM=2`). The frozen encoder is always moved to CPU
once its latents are cached (exact: it is never used again), and the runner sets
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to limit fragmentation.
Eval runs under `no_grad` and uses `EVAL_BATCH` (default 8).


## 4. Evaluation

* **Pixel**: AUROC, AP, AUPRO (`latent_draem.evaluate_maps`, project
  convention: Gaussian blur σ = 4 on 256 px maps).
* **Image**: AUROC and AP with all three aggregations — `mean`, `max`,
  `top1` (mean of the top 1% pixel scores).
* **Inference modes** (cost reported per image in `results.csv`):
  `single` (1 DiT pass, exactly one Euler step), `multi` (`--repeats`
  independent corruptions, maps averaged), `ode` (`--ode-steps` explicit Euler
  steps on the official warped time grid). `multi`/`ode` apply to A only: the
  SimpleNet arms add no test-time noise, so they run `single`.
* **Scores** (`--score`): `pixel` = `mean_c |x − D(ẑ)|`, `latent_cos` /
  `latent_l2` = token distance between `E(x)` and `ẑ` before the decoder, `disc` =
  DRAEM's learned segmentation map (SimpleNet arms; skipped for A). A comma list, or
  any localization variant (`base[+sK][+gf]`, see the `PLAN=loc` section), goes through
  one shared pass per batch (`iad/infer.py score_maps`); `--blur-sweep 0,2,4,8` writes one
  row per blur sigma. A config's `eval_size` sets the metric resolution (maps are resized
  to it), so a 448 px run is scored on the same 256 px masks as the rest.
* **Generative scores (flow path, A arms).** A comma list of `latent_cos`, `latent_l2`,
  `pixel`, `dec_diff` (`|D(z) − D(ẑ)|`) is computed for every `--mode` × `--t` setting
  from the same noise draws and DiT passes (`iad/infer.py reconstruct_scores`). `fm`
  adds the density scores (`fm_error_maps`): per token, the flow-matching error
  `mean_c (v_θ(z_t, t) − (ε − z))²` of the fine-tuned DiT (`fm_err`) and its difference
  from the released ImageNet DiT's on the same `z_t` (`fm_ratio`), at each `--fm-t` level
  with `--repeats` noise draws, plus the aggregates over the levels (`_avg` equal
  weights, `_lw` likelihood weights `(1 − t)/t`; rows with `t = -1`, `mode = fm`).
  Squared errors are heavy-tailed, so their `aupro` uses quantile-spaced thresholds;
  the usual estimate is kept as `aupro_lin`.
* **Reproducibility**: `--seed` fixes training init/data order and inference
  noise. Inference noise is per-image-index (`seed·1_000_003 + idx·97 +
  rep·13`), so results are **batch-size invariant** and comparable across model
  variants (unit test H).
* **Adaptor (F/G)** is applied to the clean latents inside `compute_losses`
  (`z0 ← A(z0)`) and to `rae.encode(x)` in `reconstruction`, so both use the
  identical adapted space; `A`'s statistics (if any) are fit on the MVTec
  **train split only** — no test leakage.
* **Outputs** under `results_dit_iad/seed<S>/<exp_id>/`: `joint_{best,last}.pt`,
  `metrics.jsonl`, `results.csv` (deduplicated rows per setting),
  `per_image.csv`, `report.md` (aggregate + per-category tables),
  `viz/<cat>_<exp>_<mode>_t<t>[_<score>].png` grids.

## 5. Deviations from the official RAE repo (all documented in code)

1. **Data/objective**: trained on MVTec normal images instead of ImageNet; the
   encoder is frozen and latents are pre-cached (exact given a frozen encoder).
2. **Null label** (1000) instead of ImageNet class labels — official CFG
   unconditional token; matches official label-dropout behaviour.
3. **Single process, step-based budget** — no DDP, `training.steps` instead of
   epochs; official optimizer/scheduler/EMA hyperparameters otherwise kept.
4. **Config plumbing**: our experiment YAMLs point at the official *training*
   config `configs/stage2/training/ImageNet256/DiTDH-XL_DINOv2-B.yaml` (it
   carries the original transport `logit-normal_0_1` + optimizer settings) and
   inject the released checkpoint path via `rae_config_overrides.stage_2.ckpt`
   (the training YAML has no `ckpt` key).
5. **Two-group optimizer** when `decoder_finetune` (decoder lr = 0.1 × base);
   the official `build_scheduler` resets all group lrs, so group lrs are
   re-applied afterwards (`iad.models.fix_param_group_lrs`).
6. **Additive corruption** `z_t = z_0 + σ·ε` (all tokens) is still in the code but
   no config uses it any more; the conditioning time is `σ/(1+σ)`.
7. `ode` inference integrates on the official warped time grid
   `warp(u) = s·u/(1+(s−1)u)`, `s = √(prod(latent)/4096) = √48`.
8. **Feature adaptor (F/G only)** — an addition, not part of the official RAE:
   a small module between the frozen encoder and the DiT/decoder
   (`iad/adaptor.py`). Experiments A–E are untouched by construction: with no
   `adaptor:` block (or `type: none`) the module is never built, and even with
   one the residual head is zero-initialized, so step 0 of F/G is numerically
   identical to B/C (unit test K asserts this to 1e-12).
9. **Memory-only switches, off by default** (`MEM=full`): activation
   recomputation (`grad_checkpoint`) and a CPU-resident EMA (`ema_device: cpu`)
   change where work/compute happens, not the math — the recomputed forward is
   bit-identical up to deterministic kernels and the EMA decay is the same
   per-parameter update. `MEM=low` enables both to fit a 24 GB card. The frozen
   encoder is always offloaded to CPU after latent caching (it is unused
   afterwards).

10. **SimpleNet-style corruption is the project default** (B–J) — an addition,
   not part of the official RAE: masked additive noise `z₀ + m·σ·ε` instead of the
   flow path, conditioning time σ/(1+σ), no noise at test time. A alone keeps the
   official flow path and loss, untouched.
11. **Latent loss and latent scoring** — additions: `loss: latent` (J) and the
   `lambda_latent` term (D/E) train on a token MSE to the clean latent;
   `score: latent_*` scores before the decoder. Neither touches the official
   objective or decoder.
12. **Discriminator (all SimpleNet arms)** — an addition: DRAEM's discriminative
   sub-network on the token grid, trained with a focal loss against the synthetic
   mask; detached by default, so it never changes the DiT's training.

## 6. Known limitations

* **Experiment A ignores the config `noise:` block during training** — the
  official `training_losses` draws its own `(t, ε)` from the transport config
  (`logit-normal_0_1` + official warp). A is the only flow-path arm; every other
  arm reads the SimpleNet keys of its `noise:` block.
* Image L1 at the *validation* step selects `best` checkpoints by validation
  loss (`val_img` / `val_fm`), not by anomaly-detection AUROC — no test-set
  leakage, but the best-loss checkpoint is not necessarily the best detector.
* Decoder fine-tuning (C/E) has no proximal/anchor regularizer to the released
  decoder weights; with few MVTec images it can overfit (compare against B).
* EMA covers the DiT (and the adaptor in F/G); a finetuned decoder is
  checkpointed raw.
* **Adaptor variants are not apples-to-apples in one respect**: with a *frozen*
  decoder (F) the adaptor must stay near the decoder's input manifold, so a
  `train_stats` affine (PatchCore/FeaNorm-style whitening) or a non-residual
  re-mapping is only meaningful with a fine-tuned decoder (G). F and G use the
  identical SimpleNet adaptor by design.
* The adaptor is tiny (~0.3 M params at `rank: 4`) next to the 840 M DiT, so a
  *null* result (F ≈ B) is the expected outcome unless the domain gap is the
  bottleneck; the BatchNorm in `simplenet` uses batch statistics during
  training and running statistics at validation/inference (SimpleNet's own
  convention).
* Per-category runs (`--scope per_category`) reset the DiT to the official
  initialization and the decoder to its released weights for every category.
* Joint training mixes all categories (categories are not model classes — the
  DiT still sees only the null label).
* Pixel maps are the channel-averaged `|x − x̂|` before blurring; no feature
  or perceptual metrics.
* Runs are CPU/GPU single-device; `fp16`/`bf16` are opt-in
  (`training.precision`), default `fp32`.

## 7. Status

**First full run (job 152776, 5 pilot categories, seed 0, 4000 steps).** Means over
carpet, grid, hazelnut, screw, transistor (image AUROC max / pixel AUROC / AUPRO):

| Arm · score | Image AUROC | Pixel AUROC | AUPRO |
|---|---|---|---|
| kNN, frozen DINOv2-B tokens | 0.969 | 0.956 | 0.861 |
| latent_draem `latent_noise` restorer, residual | 0.972 | 0.965 | 0.842 |
| **A · latent_cos** | **0.964** | **0.963** | **0.879** |
| J · latent_cos | 0.764 | 0.758 | 0.339 |
| best pixel score (E) | 0.698 | 0.812 | 0.610 |
| disc, every arm | 0.48–0.60 | ≈ 0.71 | ≤ 0.37 |

- Only A works (ties kNN, slightly better AUPRO). Every SimpleNet arm at σ = 0.1 fails:
  the corruption is near-identity, so the restorer copies real defects through, and the
  DRAEM head learns to find faint jitter that never occurs at test time. latent_draem's
  working range was σ ∈ [0.5, 1.5] → **J2 / K2**.
- Decoded (pixel) scores are weak in every arm, A included (0.62 vs 0.96 with latent_cos).
- latent_cos is inverted (< 0.5) for the image-L1-only arms B, C, F, G: without a latent
  term ẑ drifts freely where the decoder does not care.
- That run took ~11.5 h per arm because `validate()` moved the GPU EMA to the CPU after
  step 250 (`cuda:0` != `cuda`); fixed in `train.modules_to_move` (Test P).

**Job 153649 (`PLAN=next`).** A is stable over seeds 0–2: image AUROC 0.963 ± 0.001,
pixel AUROC 0.962 ± 0.001, AUPRO 0.878 ± 0.002 (kNN 0.861). Strong noise helped J and K
but not enough: J2 latent_cos 0.815 (AUPRO 0.654), K2 0.835 (0.665); the DRAEM head now
learns (J2 disc 0.814, AUPRO 0.724; K2 0.818, 0.762). Both fail where defects are
plausible features in the wrong place (screw ≈ 0.58, transistor ≈ 0.72).

**Scope.** Jobs 152776 and 153649 trained **one joint model** for the five categories --
the multi-class (unified) setting, a different problem from the standard one-class
benchmark. Every config is now `scope: per_category` (one DiT per category, reset to
the released weights each time), as are both references (kNN memory bank and
latent_draem). The joint results stay under `results_dit_iad/seed*/`; per-category
runs write to `results_dit_iad/per_category/seed*/`. `SCOPE=joint` restores the old
behaviour.

**Heavy files.** Checkpoints go to `CKPT_ROOT` (default
`/po1/rakhimov/training/rae_dit_iad/`, same `[per_category/]seed<S>/<exp_id>/` layout);
only CSVs, reports, logs and grids stay in the repo. Per-category runs save one
eval-only checkpoint per category (`<cat>_best.pt`: EMA weights, no optimizer state,
~3.5 GB, not resumable) and skip the periodic 13 GB resume points, whose writes stalled
training for minutes each. With `KEEP_CKPT=0` (default) each category is trained,
evaluated with every score and then deleted before the next one starts, so a run holds
at most one checkpoint at a time; `KEEP_CKPT=1` keeps them (e.g. for later re-scoring).

**Pipeline audit before the per-category rerun.** Two bugs found and fixed:
(1) the EMA update copied parameters only (the official `update_ema` rule), so the EMA
copy of the SimpleNet adaptor kept BatchNorm running statistics of (0, 1) while the live
adaptor normalised with real batch statistics -- validation and evaluation used that EMA
copy in eval mode, i.e. a different function from the trained one. **The joint F, G, K and
K2 rows are affected**; `train.ema_step` now mirrors buffers (Test S). (2) `report.md`
aggregated per checkpoint file, which for per-category runs is one category per row; it
now aggregates by best/last. One design change: the adaptor and the DRAEM head start from
scratch, and with decay 0.9995 over 4000 steps their EMA would still carry 13% initial
weights at the end, so they use the bias-corrected decay `min(d, (1+n)/(10+n))`
(`training.ema_warmup_aux`, default true); the DiT EMA is unchanged. Verified against the
official code: the linear path is `z_t = (1-t) z_0 + t eps` with `u_t = eps - z_0`
(t = 1 is noise), `rae.encode` adds no noise (`noise_tau: 0`), and the metrics are
latent_draem's, so the kNN bar is computed the same way.

**Job 154445 (first per-category run): learning-rate instability.** 8 of 20 arms stopped
on the non-finite guard (A at all three seeds, J, J2, J4, J5, K2). The guard's loss
printout showed finite but exploding losses (10^5-10^7 in some micro-batches next to
normal ~0.2 ones), i.e. training divergence, not bad inputs. Cause: the official
scheduler's `warmup_from_zero: false` holds the full lr from step 1 (no ramp), and the
official lr 2e-4 is for batch 1024 while we fine-tune at batch 8. Every arm on the latent
or flow-matching loss spiked (including the ones that finished: E, J3, K, K5); the
image-L1 arms never did. All configs now use lr 1e-4 (final 1e-5, decoder 1e-5) with a
400-step linear warmup from zero; the job's partial results are superseded by the rerun.

**Job 156032 (rerun at lr 1e-4 with warmup): still unstable.** 7 of 20 arms stopped on the
guard again (A seeds 0-1, J2, J4, J5, K, K2), all on the latent or flow-matching loss; A@2,
J, J3, K5 finished but skipped 1-63 updates in some categories. The image-L1 arms (B, C, F,
G, noise ablations) were clean again; D and E finished. J2 hit the limit by step 406 (lr
still in warmup, ~5e-5). The failure is persistent: once some inputs give 10^5-10^6 losses,
every later step is skipped and the weights never change again, so the run cannot recover
on its own. The DiT-DH config has `use_qknorm: false`. Fine-tuning an attention model
without QK-norm at a large Adam lr and batch 8 grows the attention logits until some
inputs blow up. The quadratic latent/FM losses feed those outliers back far more strongly
than the image L1. sqrt-scaling the official 2e-4 @ 1024 to batch 8 gives ~1.8e-5. All
arms that failed (A, J2, J4, J5, K, K2) now use lr 2e-5, final 2e-6.

**Job 156032 results are kept for the arms that finished** (B-G, J, J3, K5, A@2, the three
noise ablations; 5 categories, lr 1e-4). Their configs stay at lr 1e-4 so they match those
results. `PLAN=retry` reruns only the 7 runs the guard stopped (A at
seeds 0-1, J2, J4, J5, K, K2) at lr 2e-5 on carpet + screw. Each arm writes only to its own
`<exp_id>/`, so the finished arms' results are untouched. Caveats when comparing: the
retried arms use a 5x lower lr, and their means cover 2 categories instead of 5. Compare
them on the carpet and screw rows. A@2 finished at 1e-4, so the three A seeds no longer
share an lr. J, J3, K5 and A@2 also skipped 1-63 updates in some categories.

**Job 158158 (`PLAN=retry`, lr 2e-5, carpet + screw): all 7 runs finished.** Only J2 on
screw skipped updates (28 of 4000). Image AUROC (max, mean of carpet and screw): J5 mix
0.955 (latent_cos, AUPRO 0.904, best pixel AUROC 0.980), A seeds 0/1 0.924/0.933, J4 0.909
(disc), K2 0.904, J2 0.892 (disc), K 0.810. With the same lr, the anchored adaptor does
not help (K vs J, K2 vs J2 within 0.02); the corruption type does (strong noise, DTD
paste and the mix all beat plain J/K by about 0.1). A dropped from 0.971 (seed 2, lr 1e-4)
to 0.92-0.93 at 2e-5, so lr or seed noise moves A by ~0.04.

**`PLAN=samelr`:** A@2, J, J3 and K5 at lr 2e-5 on carpet +
screw, so every latent arm shares one lr. Their configs (A already) are now at 2e-5. The
156032 results of those four (5 categories, lr 1e-4) are moved aside as `previous_*`.

**Job 158355 (`PLAN=samelr`): all 4 runs finished, no skipped updates.** Every latent arm
is now at lr 2e-5 on carpet + screw. Image AUROC (max, mean of the two), latent_cos unless
noted: J5 mix 0.955, K5 mix + adaptor 0.949, A 0.933 +- 0.009 (3 seeds), J4 DTD 0.909
(disc), K2 0.904, J3 swap 0.901, J2 0.892 (disc), J 0.815, K 0.810. J5 and K5 match or beat
A at one seed; J5 and K5 are the only arms other than A above 0.89 on screw (0.911, 0.899).
The adaptor still does not help at the same lr (K vs J, K2 vs J2, K5 vs J5 within 0.01).
At 1e-4, K5 (0.812) and J3 (0.814) had looked weak: the lr, not the method. A at 2e-5 is
~0.03 below A seed 2 at 1e-4 (0.971), more than the seed spread.

**`PLAN=seeds` (job 158993):** J5 and K5 at seeds 1 and 2 (carpet + screw, lr 2e-5), so
the two best arms have 3 seeds like A. Carpet: J5 and K5 reach 1.000 image AUROC at every
seed (A 0.957-0.970); screw was still training when these results were pushed.

**Next (`PLAN=full`, the SLURM default):** J5 and K5 at seed 0 on all 15 MVTec categories
(lr 2e-5). Carpet and screw already ran with this config (jobs 158158, 158355) and are
kept; the other 13 categories are trained, each arm split over two GPUs (7 + 6
categories). `KEEP_RESULTS=1` makes every worker add to the arm's existing `results.csv`
instead of archiving it. A queue entry can carry its own categories: `J5:tile,wood`.

**Jobs 158993 + 159148: results.** Carpet + screw over 3 seeds (image AUROC max, mean of
the two, latent_cos): J5 0.958 +- 0.002, K5 0.954 +- 0.006, A 0.933 +- 0.009. Screw: J5
0.911/0.916/0.920, K5 0.899/0.905/0.922, A 0.892/0.903/0.914. J5's lead over A holds
beyond seed noise; the adaptor (K5) still adds nothing.

All 15 MVTec categories, seed 0, latent_cos (image AUROC max / pixel AUROC / AUPRO):
J5 0.973 / 0.939 / 0.851, K5 0.971 / 0.939 / 0.849. J5 reaches >= 0.996 on bottle,
carpet, grid, leather, metal_nut, tile, wood, zipper; it is weakest on screw 0.911, cable
0.918, toothbrush 0.944, capsule 0.950, pill 0.952, transistor 0.954. Pixel AUROC is the
weak side: metal_nut 0.862, tile 0.866, transistor 0.891, wood 0.892, cable 0.904. The
published SimpleNet averages are about 0.996 image / 0.981 pixel AUROC (test-set epoch
selection, different setup).

**`PLAN=all`:** every experiment so far, per category --
A (seeds 0–2), B–G, J, K, the three noise ablations, J2, K2, J3 token swap, J4 DTD
texture paste, J5 mix, K5 mix + adaptor (20 runs × 2 category models: carpet as
the texture, screw as the object; `CATS="..."` restores the 5 pilot categories). DTD is read
from `DTD_ROOT` (default `../latent_draem/data/dtd`, downloaded once if empty).

**`PLAN=loco`: MVTec LOCO AD** (job 161056, results below). The question: does J5, which restores the whole
token grid with global attention, catch *logical* anomalies (missing, extra or misplaced
parts that look normal patch by patch) better than per-patch methods, while staying
comparable on *structural* ones? Arms: J5 (split over two GPUs), A, J3 (token swap only:
does the swap corruption drive any logical gain?) and the frozen-token kNN control
(`rae_dit_iad.py knn`, no training: the direct test of whether the DiT adds anything over
the DINOv2 tokens). Same hyperparameters as on MVTec AD (lr 2e-5, 4000 steps, batch 8),
no tuning on LOCO. Expected: J5 logical AUROC clearly above kNN's (>= 0.05 over 3 seeds)
with structural AUROC comparable; if both are equally weak on logical, global attention
is not helping.

* Data: `LOCO_ROOT` (default `/po1/rakhimov/datasets/mvtec_loco`, the
  official archive extracted; download it from MVTec, non-commercial licence). The layout
  is detected per category (`iad/datasets.py`), so every command keeps `--mvtec-root`.
* Splits: training uses all of `train/good`; checkpoints are selected on the official
  `validation/good` split instead of a slice of train.
* Images are resized to 256 x 256 (most LOCO categories are not square, so they are
  squashed). Ground truth: the per-defect masks of an image are OR-ed for pixel AUROC and
  AUPRO.
* New columns (LOCO rows only): `img_auroc_{mean,max,top1}_{logical,structural}` (each
  type vs the good test images), `spro`, `spro_logical`, `spro_structural`: sPRO up to
  FPR 0.05 with the per-defect saturation thresholds of `defects_config.json`, FPR on the
  good test images. It runs on the 256 px maps (absolute thresholds rescaled by the area
  ratio, capped at the region area): a close approximation, not MVTec's script. For
  reported numbers, `eval --save-maps DIR` writes the blurred maps as float TIFFs at
  native resolution in the layout the official LOCO evaluation script reads.
* Results go to `results_dit_iad_loco/`, checkpoints to
  `/po1/rakhimov/training/rae_dit_iad_loco`: never mixed with the MVTec AD runs (same exp
  ids). Queue entries `J5:<cats>` split one arm over GPUs (`KEEP_RESULTS=1`); `knn` runs
  the control.

Job 161056 (seed 0, 5 LOCO categories, means; image AUROC per type = that type vs the good
test images, `max` aggregation; sPRO@0.05 is the 256 px approximation):

| arm / score | image AUROC | logical | structural | pixel AUROC | sPRO | sPRO logical | sPRO structural |
|---|---|---|---|---|---|---|---|
| kNN frozen tokens | 0.746 | **0.704** | 0.806 | **0.809** | 0.583 | **0.557** | 0.608 |
| J5 latent_cos | **0.766** | 0.689 | **0.866** | 0.714 | **0.624** | 0.525 | **0.770** |
| J5 disc | 0.717 | 0.694 | 0.751 | 0.696 | 0.493 | 0.469 | 0.532 |
| J3 latent_cos | 0.723 | 0.684 | 0.778 | 0.665 | 0.510 | 0.461 | 0.593 |
| A latent_cos | 0.675 | 0.629 | 0.737 | 0.758 | 0.494 | 0.436 | 0.570 |
| any arm, pixel | 0.556-0.570 | | | 0.54-0.55 | 0.18-0.20 | | |

* The pre-registered hypothesis fails: J5's *logical* AUROC is not above kNN's (0.689 vs
  0.704; `mean` aggregation 0.739 vs 0.749), let alone by 0.05. Global attention over the
  token grid does not, on average, turn into logical-anomaly detection.
* J5's gain over the frozen tokens is on *structural* anomalies (0.866 vs 0.806, sPRO
  0.770 vs 0.608), the same kind of gain as on MVTec AD.
* Per category the logical picture splits: J5 wins on the counting categories
  (pushpins 0.604 vs 0.517, screw_bag 0.637 vs 0.521) and loses where kNN is strong
  (breakfast_box 0.684 vs 0.844, juice_bottle 0.772 vs 0.827, splicing_connectors 0.750
  vs 0.812). One seed: the counting-category gains need seeds 1-2 before they count.
* The decoder pixel score is near chance everywhere (pixel AUROC ~0.55), as on MVTec AD.

**`PLAN=loc`: the localization ablation** (jobs 163739 + 181990, results at the end). J5's image AUROC is
0.973 over the 15 MVTec categories but its pixel AUROC is 0.939, and the worst categories
are the ones with thin or fine structure (metal_nut 0.862, tile 0.866, transistor 0.891,
wood 0.892, cable 0.904). Every J5 score is a 16x16 token map upsampled bilinearly, so a
defect boundary is smeared over a 16 px patch. The question: how much of the gap is the
grid, and which fix recovers it? All arms run at seed 0 on those 5 categories, with the
same hyperparameters as J5. Results go to `results_dit_iad_loc/`.

| option | what | cost | how it is run |
|---|---|---|---|
| 0 diagnostic | `oracle16`, `oracle32`: the GT mask area-pooled to a GxG grid and upsampled the same way, i.e. the best pixel AUROC / AUPRO *any* 16x16 (32x32) map can reach | none | eval spec |
| 1 shift TTA | `+s4` / `+s16`: the input shifted by half / quarter-patch offsets, maps un-shifted and averaged (a 2x / 4x finer effective sampling) | 4 / 16 DiT passes | eval spec |
| 2 upsampling | `--blur-sweep 0,1,2,4,8` (sigma 4 was tuned for 256 px pixel maps, not token maps) and `+gf`: guided filter, radius one token, guided by the image, so the map's edges move to the image's edges | free | eval spec |
| 3 high-res cues | `dec_diff` = `mean_c |D(E(x)) − D(ẑ)|` (the decoder's own error, which makes `pixel` weak at 0.694, appears in both terms and cancels), and products with the token map: `fuse_dec` = latent_cos · dec_diff, `fuse_pixel` = latent_cos · pixel, `fuse_disc` = disc · dec_diff. Products are scale-free: no normalization statistics needed | +1 decode | eval spec |
| 4 pixel head | `J5_pixel_head`: a small conv head (RGB at 1/4 and full resolution + token cues) on top of the DRAEM head, trained with the focal loss on the pixel Perlin mask of DTD-paste and clean samples. Inputs detached, own clip: DiT and token head train exactly as J5 | retrain (+~0.1 M params) | `pxhead` |
| 5 finer grid | `J5_grid32`: DINOv2 at 448 px (32x32 tokens), the DiT's pos_embed and RoPE re-gridded, fine-tuned as J5; metrics at 256 px | retrain, ~4x DiT time | all specs |

Tiling (running 16x16 tokens on crops) is left out: the DiT was fine-tuned on whole images,
a crop changes object scale and context, and on object categories the global layout is
part of what the DiT restores.

Each checkpoint is scored with `LOC_SCORES` (21 specs; `pxhead` specs are skipped on
checkpoints without the head) x `LOC_BLURS` before it is deleted. Reading the result:
* oracle16 well above J5's own score: the grid is not the bottleneck yet (the token
  scores themselves are noisy); fixes 1-3 can only help at the margin.
* oracle16 close to J5 and oracle32 much higher: the grid is the bottleneck, and option 5
  (or 1 and 4, which approximate a finer grid cheaply) is the fix.
* `+gf`, `fuse_*` and the blur sweep are free at test time: if one of them closes most of
  the gap, it becomes the default score for every arm.

Jobs 163739 (J5, J5_grid32) + 181990 (J5_pixel_head rerun after the grad-norm fix), seed 0,
means over metal_nut, tile, transistor, wood, cable:

| arm / score (blur) | pixel AUROC | AUPRO | image AUROC (max) |
|---|---|---|---|
| oracle16 (0) | 0.999 | 0.971 | 1.000 |
| oracle32 (0) | 1.000 | 0.992 | 1.000 |
| J5 latent_cos (4), the current score | 0.883 | 0.780 | 0.974 |
| J5 disc (4) | 0.899 | 0.799 | 0.920 |
| J5 fuse_disc (8) | 0.920 | 0.824 | 0.965 |
| J5 dec_diff (4) / pixel (4) | 0.802 / 0.565 | 0.724 / 0.318 | 0.902 / 0.621 |
| J5 latent_cos+s4 (4) | 0.838 | 0.714 | 0.915 |
| J5_pixel_head pxhead (4) | 0.913 | 0.851 | 0.947 |
| J5_grid32 latent_cos (4) | 0.879 | 0.773 | 0.974 |
| J5_grid32 disc (4) | 0.906 | 0.867 | 0.970 |
| J5_grid32 disc+gf (8) | **0.924** | 0.865 | 0.961 |
| J5_grid32 fuse_disc (8) | 0.910 | 0.842 | **0.980** |

* Sanity: the retrained J5 reproduces job 159148 on these categories (latent_cos pixel
  AUROC 0.883 both times), and every score J5_pixel_head shares with J5 is identical to
  the last digit (the detached head changes nothing else).
* **The 16x16 grid is not the bottleneck.** A perfect 16x16 map reaches 0.999 pixel AUROC
  and 0.971 AUPRO; J5 is at 0.883 / 0.780. The gap is the quality of the token scores, not
  their resolution, and J5_grid32 confirms it: 4x the tokens leaves latent_cos unchanged
  (0.879 / 0.773).
* What helps is a *learned* map. The DRAEM head, the pixel head and the 32x32 head all beat
  the restoration residual on pixel AUROC and AUPRO (best AUPRO: grid32 disc 0.867, pixel
  head 0.851, vs 0.780). The finer grid helps the head (+0.07 AUPRO, +0.05 image AUROC
  over 16x16 disc) but not the residual.
* Free at test time: `fuse_disc` (disc x dec_diff) at blur 8 takes J5 from 0.883 / 0.780
  to 0.920 / 0.824 at -0.009 image AUROC. Learned maps prefer blur 8; latent_cos does not
  care. `dec_diff` repairs the decoder score (pixel AUROC 0.565 -> 0.802) but stays below
  the token scores; `+gf` adds +0.01-0.02 pixel AUROC to disc, mixed on AUPRO.
* The heads trade categories: they lose on transistor (pixel AUROC 0.73-0.79 vs latent_cos
  0.889; its defects are misplaced or missing parts, unlike the synthetic DTD / Perlin
  pastes they learn from) and the 16x16 disc has false positives on wood (image AUROC
  0.778). The image score stays latent_cos (0.974) except grid32 fuse_disc (0.980).
* Shift TTA hurts (image AUROC 0.974 -> 0.915). The drop is in the `max` aggregation
  (`mean`: 0.966 -> 0.953), which points to the reflect-padded strip a shift adds at the
  border showing up as an anomaly on normal images, not to shifting itself. Not tested
  further: the checkpoints were deleted (KEEP_CKPT=0); a fix would average each pixel only
  over the shifts where it is real content.

**`PLAN=draem`: exact DRAEM with the RAE DiT as the reconstructive network** (job
184325, results below). No earlier arm ran DRAEM as published: B–G used a pixel loss but SimpleNet's
near-identity latent noise, and J4/J5 paste DTD textures but train in latent space with a
token-grid head. The open question from the localization ablation: the raw pixel residual
fails because the RAE decoder is lossy (PSNR ≈ 20, pixel AUROC 0.565), but DRAEM's
discriminator exists to learn which reconstruction differences are defects. Can it see
through the decoder's error?

| DRAEM component | DR_draem |
|---|---|
| anomaly | Perlin mask filled with a DTD texture in the image, opacity U(0.2, 1), half the samples clean (`noise.kind: dtd`, `p_clean: 0.5`) |
| reconstruction | E(x_aug) → DiT → D(ẑ); loss L2 + (1 − SSIM) against the clean image (`loss: draem`), gradients through the frozen decoder into the DiT |
| discriminator | DRAEM's U-Net (`iad/disc.py DraemUNet`, base 64, six stages, skip decoder) on [x_aug, D(ẑ)] at 256 px; focal loss against the pixel mask; trained jointly (`detach: false`) |
| score | the U-Net's sigmoid map (`--score draem`); image score = its max after blur |

* Deviations: GroupNorm instead of BatchNorm (micro-batch 2), one sigmoid logit instead
  of a 2-way softmax, no imgaug colour augmentation of the textures, 4000 steps at batch
  8 (DRAEM: 700 epochs), and of course RAE's encoder/decoder in place of DRAEM's
  autoencoder.
* Two arms: `DR_draem` (exact, no latent term) and `DR_draem_lat` (+ the J latent restore
  term, `lambda_latent: 1`). Without it, the image-only arms let ẑ drift where the decoder
  does not care (latent_cos was inverted in B, C, F, G).
* Scores (`DRAEM_SCORES`): `draem`, `draem+gf`, `latent_cos`, `pixel`, `dec_diff`,
  `oracle16`; blur sweep `LOC_BLURS`. Same 5 categories and seed as `PLAN=loc`, results
  join `results_dit_iad_loc/`, so the comparison is direct: J5 `fuse_disc` (0.920 / 0.824)
  and J5_grid32 `disc` (0.906 / 0.867).
* Reading it: `draem` well above `pixel` means the U-Net learns past the decoder's
  error; if it also beats J5's learned token maps, pixel-space DRAEM is the better
  segmenter on RAE. If `draem` stays near `pixel`, the decoder loses the defect information
  for good and latent-space heads are the right design.
* Cost: every step decodes and backpropagates through the decoder and the U-Net, like the
  B–G arms; `MEM=low` covers a 24 GB card.

**Job 184325 (`PLAN=draem`, seed 0).** Image AUROC / pixel AUROC / AUPRO, blur σ = 4.
DR_draem's transistor run diverged (non-finite DiT gradients from step 765; stopped at
201 skipped steps of 968), so its means are over the other 4 categories, and every row
is shown on those 4 for a like-for-like comparison:

| Arm · score | 4 categories (no transistor) | all 5 |
|---|---|---|
| DR_draem · draem | 0.963 / 0.930 / **0.913** | (transistor diverged) |
| DR_draem · draem+gf, σ = 2 | 0.959 / 0.947 / 0.878 | |
| DR_draem_lat · draem | 0.943 / 0.887 / 0.887 | 0.931 / 0.846 / 0.831 |
| DR_draem_lat · latent_cos | 0.923 / 0.886 / 0.817 | 0.862 / 0.882 / 0.791 |
| J5 · latent_cos | **0.978** / 0.882 / 0.795 | 0.974 / 0.883 / 0.780 |
| J5 · fuse_disc, σ = 8 | 0.974 / 0.940 / 0.845 | 0.965 / 0.920 / 0.824 |
| J5_pixel_head · pxhead | 0.979 / 0.947 / 0.908 | 0.947 / 0.913 / 0.851 |
| J5_grid32 · disc | 0.974 / 0.950 / **0.916** | 0.970 / 0.906 / 0.867 |

* The U-Net does see through the decoder: `draem` reaches 0.913 AUPRO where `pixel` and
  `dec_diff` stay at 0.51 and 0.33. It ties the best latent-space maps (J5_grid32 `disc`
  0.916, `pxhead` 0.908) but does not beat them, and its image AUROC is below J5's
  `latent_cos` (0.963 vs 0.978).
* Exact DRAEM leaves `latent_cos` near chance (0.611 image AUROC, 4 categories): with no
  latent term ẑ drifts wherever the frozen decoder does not care, as in B, C, F, G.
* The latent term (DR_draem_lat) restores `latent_cos` (0.862 on 5) and kept transistor
  stable, but costs the U-Net map (AUPRO 0.913 → 0.887 on 4).
* Transistor: the J5 lr (2e-5, no QK-norm) is at the edge of stability once the loss runs
  through the decoder and a jointly trained U-Net.

**`PLAN=draemdec`: the same two arms with the decoder fine-tuned** (job 185537, results below):
`DR_draem_dec` and `DR_draem_lat_dec`, which differ from their `PLAN=draem` pairs only in
`decoder_finetune: true` (decoder lr = 0.1 × DiT lr = 2e-6, as in C, E, G). Together with
job 184325 this is a 2×2: latent term on/off × decoder frozen/fine-tuned.

* Why: the frozen decoder caps the reconstruction (normal MVTec PSNR ≈ 20, SSIM 0.56,
  `rae_fidelity`). With it frozen, the only way to lower L2 + (1 − SSIM) is to move ẑ off
  the encoder's latents, and the U-Net must look through image-wide decoder error. A
  trainable decoder can absorb that pressure, as DRAEM's own autoencoder does. In the
  first run decoder fine-tuning raised the decoded pixel AUROC B → C 0.752 → 0.795 and
  D → E 0.736 → 0.812, though at σ = 0.1.
* The fine-tuned decoder is saved in each checkpoint and used for every decoded score, so
  `dec_diff` still cancels the (new) decoder's own error.
* Reading it: `draem` up and `latent_cos` unchanged in DR_draem_dec means the decoder was
  the bottleneck; `latent_cos` recovering without the latent term would mean the decoder
  took over the drift. Watch transistor: the decoder's gradients join the same clipped
  norm, so divergence may get worse; if it does, the lever is a lower DiT lr for these arms.
* Cost: as `PLAN=draem` plus the decoder's gradients and AdamW state; `MEM=low` if a
  card runs out.

**Job 185537 (`PLAN=draemdec`, seed 0).** Image AUROC / pixel AUROC / AUPRO, blur σ = 4
unless noted, with the `PLAN=draem` arms for the 2×2. Both new arms trained all 5
categories with 0 skipped steps, transistor included:

| Arm · score | 4 categories (no transistor) | all 5 |
|---|---|---|
| DR_draem · draem | 0.963 / 0.930 / **0.913** | (transistor diverged) |
| DR_draem_dec · draem | 0.954 / 0.909 / 0.910 | 0.942 / 0.882 / 0.858 |
| DR_draem_lat · draem | 0.943 / 0.887 / 0.887 | 0.931 / 0.846 / 0.831 |
| DR_draem_lat_dec · draem | 0.956 / 0.911 / 0.902 | 0.954 / 0.876 / 0.847 |
| DR_draem_dec · draem+gf, σ = 2 | 0.951 / 0.943 / 0.881 | 0.941 / 0.924 / 0.846 |
| DR_draem_dec · latent_cos | 0.637 / 0.502 / 0.489 | 0.627 / 0.493 / 0.479 |
| DR_draem_lat · latent_cos | 0.923 / 0.886 / 0.817 | 0.862 / 0.882 / 0.791 |
| DR_draem_lat_dec · latent_cos | **0.969** / 0.882 / 0.817 | 0.960 / 0.885 / 0.786 |
| DR_draem_lat · dec_diff, σ = 8 | 0.643 / 0.650 / 0.424 | 0.564 / 0.565 / 0.344 |
| DR_draem_lat_dec · dec_diff, σ = 8 | 0.777 / 0.773 / 0.632 | 0.737 / 0.719 / 0.589 |
| J5_grid32 · disc | 0.974 / 0.950 / **0.916** | 0.970 / 0.906 / 0.867 |

* The decoder was not the bottleneck of the U-Net map: `draem` AUPRO is 0.913 → 0.910
  without the latent term and 0.887 → 0.902 with it (4 categories). `pixel` stays at
  0.52–0.55 AUPRO in all four arms.
* Without the latent term the decoder does not take over the drift: DR_draem_dec's
  `latent_cos` stays near chance (0.637; tile 0.13, inverted).
* With the latent term, the fine-tuned decoder makes the latent and decoded scores
  useful: `latent_cos` image AUROC 0.862 → 0.960 on 5 (J5: 0.974), and `dec_diff` AUPRO
  0.344 → 0.589 (σ = 8).
* Transistor no longer diverged (DR_draem_dec `draem` 0.890 / AUPRO 0.649,
  DR_draem_lat_dec 0.946 / 0.626; J5_grid32 `disc` 0.955 / 0.674). With one seed this may
  be luck rather than the decoder.
* Verdict: DR_draem_lat_dec is the most balanced pixel-space DRAEM arm, but no DRAEM arm
  beats J5_grid32 `disc`, which stays the localization choice.

**`PLAN=ad2`: MVTec AD 2** (the default plan; job 184312, results below). The question: does the best
configuration so far transfer to a harder benchmark (small, low-contrast defects, high
resolution, transparent and reflective objects) with no tuning? It is the localization
winner from above, run on all 8 categories, seed 0, the same hyperparameters (lr 2e-5,
4000 steps, batch 8):

* Arms: **J5** (one GPU, all 8 categories), **J5_grid32** (three GPUs) and the frozen-token
  **kNN** control. No A and no LOCO-style arm search: this tests the recipe, not the matrix.
* Scores (`AD2_SCORES`, one DiT pass per checkpoint): `latent_cos` (image score),
  `disc`, `fuse_disc`, `disc+gf`, `fuse_disc+gf` (map scores), `dec_diff` (the fusion's
  ingredient), `oracle16` / `oracle32`. Blur sweep 0, 2, 4, 8 (`AD2_BLURS`). Shift TTA is
  left out until the padding bug is fixed.
* The oracles matter more here than on MVTec AD: AD 2 defects are often a few pixels at
  native resolution, so the ceiling of a 16x16 / 32x32 map at 256 px eval may be well
  below 1. If oracle16 falls far, resolution *is* the bottleneck on AD 2 and grid32
  should win clearly; if it stays near 1, the result on MVTec AD carries over.
* Data: `AD2_ROOT` (default `/po1/rakhimov/datasets/mvtec_ad_2/mvtec_ad_2`). The layout
  is detected per category (`iad/datasets.is_ad2`: a `test_public/` folder). Training uses
  all of `train/good`, checkpoints are selected on the official `validation/good`, and
  testing uses `test_public/{good,bad}` with masks from
  `test_public/ground_truth/bad/<stem>_mask.png`. The private test splits have no labels
  (MVTec's evaluation server) and are not read. A `bad` image without a mask is an error,
  and the job checks the layout and prints per-category counts before using any GPU.
* Images and masks are resized (squashed) to 256 x 256 for metrics, 448 for grid32
  input, as everywhere else.
* New columns (AD 2 rows only): `aupro_005` (AUPRO up to FPR 0.05, the AD 2 paper's
  AU-PRO_0.05) and `px_f1max` (pixel F1 at the best threshold). The paper's headline SegF1
  uses a threshold fixed without test labels, so `px_f1max` is an upper bound on it, not
  the same number.
* Results go to `results_dit_iad_ad2/`, checkpoints to `/po1/rakhimov/training/rae_dit_iad_ad2`
  (deleted after scoring, `KEEP_CKPT=0`).
* Expected, if the recipe transfers: J5 latent_cos above kNN on image AUROC, grid32
  disc / fuse_disc ahead of J5 on AUPRO@0.05, and both well below the MVTec AD numbers.
  Run `PLAN=ad2 sbatch slurm_dit_iad.sh` (or plain `sbatch slurm_dit_iad.sh`).

**Job 184312 (`PLAN=ad2`, seed 0).** J5_grid32 diverged on fruit_jelly (non-finite DiT
gradients from step 749, latent loss 10³–10⁴; stopped at 201 skipped steps of 954), so the
means are over the 7 categories every arm finished. Each score at its best blur;
image AUROC / pixel AUROC / AUPRO / AUPRO@0.05 / pixel F1-max:

| Arm · score | Image | Pixel | AUPRO | AUPRO@0.05 | F1-max |
|---|---|---|---|---|---|
| kNN, frozen tokens | 0.631 | 0.842 | 0.375 | 0.165 | 0.212 |
| J5 · latent_cos, σ = 4 | 0.631 | 0.837 | 0.307 | 0.142 | 0.202 |
| J5 · fuse_disc+gf, σ = 0 | 0.624 | 0.876 | 0.360 | 0.162 | 0.268 |
| J5_grid32 · latent_cos, σ = 0 | 0.676 | 0.866 | 0.456 | **0.245** | 0.286 |
| **J5_grid32 · fuse_disc, σ = 4** | **0.695** | 0.897 | 0.476 | 0.242 | 0.382 |
| J5_grid32 · fuse_disc+gf, σ = 2 | 0.675 | **0.900** | **0.485** | 0.229 | **0.388** |
| oracle16 | — | 0.998 | 0.941 | 0.768 | 0.682 |
| oracle32 | — | 0.999 | 0.986 | 0.914 | 0.786 |

* The recipe does not transfer: nothing passes 0.70 image AUROC, and J5 only ties kNN
  (0.631). Can and wallplugs are near chance for every score (can F1-max ≈ 0); vial is the
  best category (grid32 fuse_disc AUPRO@0.05 0.630).
* Resolution is a real bottleneck on AD 2, unlike MVTec AD: a perfect 16×16 map reaches
  only 0.768 AUPRO@0.05 (sheet_metal 0.403, fruit_jelly 0.527, walnuts 0.590), a perfect
  32×32 map 0.914.
* So grid32 wins on every metric: AUPRO 0.360 → 0.485, F1-max 0.268 → 0.388, image AUROC
  0.631 → 0.695. Unlike on MVTec AD, its `latent_cos` gains too (AUPRO 0.307 → 0.456).
* Everything is scored at 256 px, far below AD 2's native resolution, so small defects are
  partly lost before any model sees them; the oracles include that loss.
* With DR_draem's transistor this is the second run to diverge near step 750 at lr 2e-5
  (no QK-norm); `PLAN=stab` reruns fruit_jelly with a loss-spike guard and with lr 1e-5.

**`PLAN=stab`: training stability** (job 200463, results below). Two runs diverged near step 750 at
lr 2e-5: J5_grid32 on AD 2 fruit_jelly (job 184312) and DR_draem on MVTec transistor
(job 184325). Before scaling up, this plan checks two fixes on exactly those runs:

| Arm | Change from its base | Runs on |
|---|---|---|
| `J5_grid32_guard` | + loss-spike guard | AD 2 fruit_jelly |
| `DR_draem_guard` | + loss-spike guard | MVTec transistor |
| `J5_grid32_lr1e5` | lr 1e-5 → 1e-6 (half), no guard | AD 2 fruit_jelly; MVTec transistor, cable |

* What fruit_jelly's log shows: loss 0.037 and grad norm about 0.1 at step 700, then
  10³–10⁴ on most micro-batches from step 749 (fp32, so not an overflow). The weights had
  stepped off a cliff, and the non-finite guard could only skip the inf gradients: it kept
  the broken weights, and the finite-but-huge steps that got through made it worse.
* The guard (`training.spike_guard`, `iad/train.py SpikeGuard`, off by default):
  * every step's mean loss is compared with the median of the last 50 accepted steps;
    above 10× (or a non-finite DiT gradient) the whole update is skipped, EMA included;
  * 3 such steps in a row mean the weights are broken: the DiT, the head (and a
    fine-tuned decoder) and the AdamW moments are restored from a CPU snapshot taken
    every 100 accepted steps, and the lr is halved for the rest of the run;
  * the step counter, schedule and batch RNG keep going, so the retried steps see new
    batches and the run still ends at 4,000 steps; more than 5 rollbacks stop the run;
  * with no spike it never changes anything (snapshots are copies), so results are
    identical to the unguarded arm; logs and `summary.json` report `spike_steps`,
    `rollbacks` and the final `lr_scale`;
  * cost: one CPU copy of the trainable state (about 10 GB host RAM for the DiT-XL plus
    its AdamW moments) and a few seconds per snapshot. The EMA is not snapshotted.
* `J5_grid32_lr1e5` is the simple alternative. Its transistor and cable runs price the
  lower lr where 2e-5 was stable (J5_grid32 `disc` 0.955 / 0.954 image AUROC).
* Results join the runs they fix: AD 2 rows in `results_dit_iad_ad2/`, MVTec rows in
  `results_dit_iad_loc/` (per-queue `QENV` in `slurm_dit_iad.sh`). Same scores and blurs
  as `PLAN=ad2` and `PLAN=loc` / `PLAN=draem`.
* Reading it: the guard passes if fruit_jelly and transistor finish with a few
  rollbacks at most and their scores sit in the range of the other categories. If the
  guard keeps rolling back, or lr 1e-5 matches 2e-5 on transistor and cable, the lower
  lr becomes the default instead.

**Job 200463 (`PLAN=stab`, seed 0).** All four runs finished 4,000 steps (job 198541
never started: node yagi39 had lost a GPU and CUDA failed to initialise).

| Run | Guard activity | Outcome |
|---|---|---|
| DR_draem_guard · transistor | non-finite DiT gradients from step 714 (losses normal); 11 steps skipped, 2 rollbacks to the step-700 snapshot, lr × 0.25 | finished; `draem` 0.850 / 0.717 / 0.600 (DR_draem_dec 0.890 / 0.773 / 0.649) |
| J5_grid32_guard · AD 2 fruit_jelly | none: 0 spikes, 0 rollbacks | finished; no divergence this time |
| J5_grid32_lr1e5 · AD 2 fruit_jelly | (no guard) | finished |
| J5_grid32_lr1e5 · transistor, cable | (no guard) | finished |

AD 2 fruit_jelly, image AUROC / pixel AUROC / AUPRO / AUPRO@0.05 / F1-max:

| Arm · score | fruit_jelly |
|---|---|
| J5_grid32_guard · latent_cos, σ = 0 | 0.820 / 0.948 / 0.677 / **0.463** / **0.361** |
| J5_grid32_guard · fuse_disc, σ = 4 | 0.627 / **0.955** / 0.588 / 0.182 / 0.350 |
| J5_grid32_lr1e5 · latent_cos, σ = 0 | **0.857** / 0.941 / **0.696** / 0.448 / 0.299 |
| J5_grid32_lr1e5 · fuse_disc, σ = 4 | 0.450 / 0.941 / 0.478 / 0.106 / 0.334 |

MVTec AD, image AUROC / pixel AUROC / AUPRO, lr 2e-5 (J5_grid32, job 181990) vs 1e-5:

| Score | transistor 2e-5 | transistor 1e-5 | cable 2e-5 | cable 1e-5 |
|---|---|---|---|---|
| latent_cos, σ = 4 | 0.953 / 0.887 / 0.679 | 0.940 / 0.884 / 0.695 | 0.924 / 0.926 / 0.836 | 0.918 / 0.926 / 0.859 |
| disc, σ = 4 | 0.955 / 0.729 / 0.674 | 0.972 / 0.788 / 0.648 | 0.954 / 0.936 / 0.878 | 0.951 / 0.931 / 0.843 |
| fuse_disc, σ = 8 | 0.984 / 0.812 / 0.711 | 0.977 / 0.862 / 0.700 | 0.923 / 0.876 / 0.804 | 0.895 / 0.870 / 0.793 |
| disc+gf, σ = 2 | 0.972 / 0.752 / 0.702 | 0.975 / 0.808 / 0.674 | 0.954 / 0.942 / 0.885 | 0.949 / 0.935 / 0.852 |

* The guard works where it was needed: DR_draem's transistor run hit non-finite gradients
  at step 714, close to where job 184325 died (765), and was carried through by two
  rollbacks. The losses were normal on those steps, so the failure is in the backward
  pass, not a loss spike. It rescues the run, not its quality: `draem` stays below the
  decoder fine-tuned arm.
* The fruit_jelly divergence did not come back with the same seed and code (GPU
  nondeterminism), so the guard was never triggered there; it also cost nothing (3.57 s
  per step vs 3.56 unguarded). fruit_jelly is one of the easier AD 2 categories:
  `latent_cos` 0.82 image AUROC vs a 7-category mean of 0.676.
* lr 1e-5 is not free: on fruit_jelly the head-based maps drop (fuse_disc AUPRO@0.05
  0.182 → 0.106), and on cable `disc` / `disc+gf` AUPRO lose 0.03. `latent_cos` is about
  unchanged.
* Decision: keep lr 2e-5 with the guard. `J5_grid32_guard` is the `PLAN=full15` arm.

**`PLAN=full15`: J5_grid32 on all 15 MVTec AD categories** (job 208312 seed 0, results below; arm `J5_grid32_guard`). The
localization winner has only run on the 5 hardest categories. This gives the headline
numbers on the full benchmark:

* Arm: `FULL15_ARM`, default `J5_grid32_guard` (set `FULL15_ARM=J5_grid32_lr1e5` if
  `PLAN=stab` favours the lower lr), plus the frozen-token kNN control.
* Scores `FULL15_SCORES` (the AD 2 set: `latent_cos`, `disc`, `dec_diff`, `fuse_disc`,
  `disc+gf`, `fuse_disc+gf`, oracles) at blurs 0, 2, 4, 8. Mean image AUROC, pixel AUROC
  and AUPRO over 15 categories.
* Seeds: seed 0 first (4 GPUs, about 17 h), then `SEEDS="1 2" PLAN=full15` (about 34 h,
  no kNN) for mean ± std.
* Results in `results_dit_iad_full15/`, checkpoints under
  `/po1/rakhimov/training/rae_dit_iad_full15` (deleted after evaluation).

**Job 208312 (`PLAN=full15`, seed 0).** All 15 categories finished 4,000 steps. Means over
15 categories, image AUROC / pixel AUROC / AUPRO:

| Arm · score | 15 categories |
|---|---|
| kNN, frozen 16×16 tokens, σ = 4 | **0.979** / 0.956 / 0.879 |
| J5 (16×16) · latent_cos, σ = 4 (job 159148) | 0.973 / 0.939 / 0.851 |
| J5_grid32_guard · latent_cos, σ = 8 | 0.977 / 0.942 / 0.868 |
| J5_grid32_guard · fuse_disc, σ = 8 | 0.974 / **0.959** / 0.877 |
| J5_grid32_guard · fuse_disc+gf, σ = 4 | 0.975 / 0.958 / 0.880 |
| J5_grid32_guard · disc+gf, σ = 0 | 0.951 / 0.950 / **0.883** |
| oracle16 / oracle32 | — / 0.999 / 0.977 · — / 1.000 / 0.994 |

Per category (image AUROC: `latent_cos` σ 4, `fuse_disc+gf` σ 4, kNN; AUPRO: `disc+gf`
σ 0, `fuse_disc+gf` σ 4, kNN):

| Category | Image lat / fdgf / kNN | AUPRO dgf / fdgf / kNN |
|---|---|---|
| bottle | 1.000 / 1.000 / 1.000 | **0.949** / 0.937 / 0.925 |
| cable | 0.929 / 0.931 / **0.967** | **0.882** / 0.793 / 0.864 |
| capsule | 0.930 / 0.921 / **0.980** | 0.870 / 0.700 / **0.894** |
| carpet | 0.996 / **0.998** / 0.994 | 0.952 / **0.955** / 0.907 |
| grid | 1.000 / 1.000 / 1.000 | **0.967** / 0.964 / 0.945 |
| hazelnut | **0.999** / **0.999** / 0.991 | 0.940 / 0.935 / **0.951** |
| leather | 1.000 / 0.997 / 1.000 | 0.784 / 0.875 / **0.925** |
| metal_nut | 1.000 / 1.000 / 1.000 | **0.955** / 0.934 / 0.931 |
| pill | 0.966 / 0.969 / **0.981** | 0.926 / 0.928 / **0.940** |
| screw | **0.922** / 0.841 / 0.903 | 0.736 / **0.865** / 0.757 |
| tile | 0.999 / 0.990 / **1.000** | **0.928** / 0.867 / 0.764 |
| toothbrush | 0.947 / **1.000** / 0.925 | 0.845 / 0.886 / **0.909** |
| transistor | 0.951 / **0.984** / 0.959 | 0.694 / 0.709 / **0.746** |
| wood | **0.998** / 0.995 / 0.988 | 0.876 / **0.895** / 0.890 |
| zipper | 0.998 / 0.999 / 0.999 | 0.937 / **0.954** / 0.834 |

* On the full benchmark the DiT ties frozen-token kNN: image AUROC 0.977 vs 0.979, pixel
  0.959 vs 0.956, AUPRO 0.883 vs 0.879. The 5 localization categories (`PLAN=loc`) had
  made it look better than it is.
* The two win on different categories. The DiT is far ahead on regular textures and
  thin structures: tile AUPRO 0.928 vs 0.764, zipper 0.954 vs 0.834, screw 0.865 vs
  0.757, carpet 0.955 vs 0.907. kNN is ahead on leather (0.925 vs 0.875), transistor
  (0.746 vs 0.709), capsule and pill, and on image AUROC for cable (0.967 vs 0.931) and
  capsule (0.980 vs 0.930).
* Grid32 against the 16×16 J5 (job 159148): image 0.973 → 0.977, pixel 0.939 → 0.959,
  AUPRO 0.851 → 0.883.
* The guard was essential, not a rarity: it skipped steps in 7 of 15 categories (pill,
  screw, hazelnut, tile, leather, transistor, metal_nut) with losses up to 1,819,
  and rolled back in 3: screw (1, lr × 0.5), hazelnut (1, lr × 0.5), tile (2, lr ×
  0.25). Without it those runs would likely have diverged like fruit_jelly. The 16×16 J5
  runs never needed it, so the instability comes with the 32×32 grid at lr 2e-5.
* The bar from the literature is higher still: PatchCore reports about 0.991 image /
  0.981 pixel AUROC (mid-level features, neighbourhood pooling, 224 px+).

**`PLAN=closing`: the closing test** (job 214507, results below). Two questions are still open, and
they are the two that decide whether this line of work continues.

*Was the DiT ever used as a generative model?* No. Arm A is the only arm trained with
RAE's own objective (flow matching on normal images, no synthetic anomalies), and every
A row in `results_dit_iad*/` is the same setting: `single`, t = 0.5, one noise draw. That
is one Euler step from a half-noised latent, a denoiser. It scored 0.963 ± 0.001 image
AUROC on the 5 pilot categories (joint model) against kNN's 0.969, and 0.933 ± 0.009 on
carpet + screw per category. The `multi` and `ode` modes were written and tested but no
job ran them. From J on, every arm is a restorer trained on synthetic anomalies with no
test-time noise: a discriminative use of the DiT's weights, not a generative one.

*Does the ImageNet-pretrained DiT matter?* Never measured: every arm starts from the
released checkpoint.

The plan, on all 15 MVTec AD categories at 16×16 tokens, seed 0, 4,000 steps:

| GPU | Arm | What it answers |
|---|---|---|
| 0, 1 | `A_guard` (A + the loss-spike guard) | the DiT as a generative model |
| 0, 1 | then `A_scratch_lr1e4` (random DiT, lr 1e-4) | does that need the pretrained DiT |
| 2, 3 | `J5_scratch` (J5, random DiT, lr 2e-5) | what the pretrained DiT adds to the restorer |
| 2, 3 | then `J5_scratch_lr1e4` | the same at a from-scratch lr |

The from-scratch arms use the same architecture, steps and batch; their DiT EMA gets the
warm-up decay the heads already have (`training.ema_warmup_dit`), otherwise it would end
at 13% random initial weights. References already on disk for the same 15 categories: kNN
0.979 / 0.956 / 0.879 and J5 `latent_cos` 0.973 / 0.939 / 0.851 (both blur σ = 4).

`A_guard` is evaluated three ways, all from the same checkpoint:

* **Restoration by sampling.** Noise the latent to t ∈ {0.3, 0.5, 0.7}, then: `single`
  (one Euler step, the old protocol), `multi` (4 noise draws, maps averaged), `ode` (50
  Euler steps of the learned ODE back to data: a sample of the normal-data model that
  stays close to the input). Each restoration is read as `latent_cos` and as `dec_diff`,
  which puts RAE's decoder in the loop.
* **Density.** `fm_err` at t ∈ {0.1, 0.3, 0.5, 0.7, 0.9}, 4 draws each: how badly the
  fine-tuned model explains each token. No restoration is involved.
* **Density against the prior.** `fm_ratio` = `fm_err` minus the released DiT's error.
  Tokens that are hard for any model (texture phase, pose) cancel; a defect should be
  ordinary to the ImageNet model and implausible to the normal-data model. This is the
  one score that uses both things RAE provides, the pretrained DiT and its objective.

Stop rule, fixed before the run. Three primary settings, each at blur σ = 4 (kNN's
setting) and image AUROC from the map maximum, as everywhere else:

1. `ode`, t = 0.5, `latent_cos`
2. `multi` (4 draws), t = 0.5, `latent_cos`
3. `fm_ratio_avg`

The topic continues only if a primary setting beats kNN on the 15-category mean by 0.005
image AUROC (≥ 0.984) or by 0.02 AUPRO (≥ 0.899). Every other row (133 more settings per
category) is exploratory: picking the best of them on the test set would inflate the
result by about the size of the margin, so one that clears it counts only after seeds 1
and 2 confirm it. The controls do not enter the stop rule. They decide what the write-up
can say: if `J5_scratch` is within 0.005 image AUROC of J5, the pretrained DiT added
nothing to the restorer.

```bash
PLAN=closing sbatch --exclude=yagi39 slurm_dit_iad.sh
```

About 13 h for the first arm of each queue (`A_guard`, `J5_scratch`), about 26 h for the
whole job. Results in `results_dit_iad_closing/`, checkpoints under
`/po1/rakhimov/training/rae_dit_iad_closing` (deleted after evaluation). `A_guard` also
writes one grid of restorations per mode at t = 0.5 to `viz/`.

**Job 214507 (`PLAN=closing`, seed 0).** All four arms finished 4,000 steps in all 15
categories; the spike guard never fired. The random-init arms really started from random
weights (A_scratch_lr1e4 training loss 2.1 at step 50 vs 0.25 for A_guard, carpet).
Means over 15 categories, blur σ = 4, image AUROC / pixel AUROC / AUPRO:

| Arm · setting | 15 categories |
|---|---|
| kNN, frozen 16×16 tokens | 0.979 / 0.956 / 0.879 |
| **Primary** A_guard · ode, t = 0.5, latent_cos | 0.931 / 0.942 / 0.846 |
| **Primary** A_guard · multi (4 draws), t = 0.5, latent_cos | 0.950 / 0.953 / 0.868 |
| **Primary** A_guard · fm_ratio_avg | 0.975 / 0.963 / 0.884 |
| A_guard · single, t = 0.5, latent_cos (the old protocol) | 0.941 / 0.950 / 0.858 |
| A_guard · fm_err_avg | 0.939 / 0.949 / 0.877 |
| released DiT alone · fm_ref_avg | 0.688 / 0.798 / 0.636 |
| A_scratch_lr1e4 · multi, t = 0.5, latent_cos | 0.982 / 0.967 / 0.902 |
| A_scratch_lr1e4 · multi, t = 0.7, latent_cos | 0.982 / 0.966 / **0.907** |
| A_scratch_lr1e4 · ode, t = 0.5, latent_cos | 0.981 / 0.965 / 0.898 |
| A_scratch_lr1e4 · fm_err_avg | 0.977 / 0.964 / 0.891 |
| A_scratch_lr1e4 · fm_ratio_avg | 0.979 / 0.964 / 0.883 |
| J5 (pretrained DiT, lr 2e-5, job 159148) · latent_cos | 0.973 / 0.939 / 0.851 |
| J5_scratch (lr 2e-5) · latent_cos | 0.977 / 0.954 / 0.853 |
| J5_scratch_lr1e4 · latent_cos | 0.985 / 0.952 / 0.863 |
| J5_scratch_lr1e4 · fuse_disc | **0.989** / **0.969** / 0.882 |

`dec_diff` (any mode and t): A_guard 0.61-0.69 image AUROC, AUPRO 0.51-0.60;
A_scratch_lr1e4 0.73-0.81, AUPRO 0.64-0.69. Cost per test image (A arms): single 0.11 s,
multi 0.23 s, ode 1.30 s, density scores 1.03 s.

Per category (image AUROC | AUPRO; kNN, A_guard multi t0.5, A_guard fm_ratio_avg,
A_scratch_lr1e4 multi t0.5, J5, J5_scratch, J5_scratch_lr1e4; latent_cos unless named):

| Category | Image AUROC | AUPRO |
|---|---|---|
| bottle | 1.000 / 0.999 / 1.000 / 1.000 / 0.999 / 1.000 / 1.000 | 0.925 / 0.933 / 0.903 / 0.932 / 0.846 / 0.903 / 0.896 |
| cable | 0.967 / 0.887 / 0.955 / 0.974 / 0.918 / 0.939 / 0.972 | 0.864 / 0.813 / 0.878 / 0.897 / 0.746 / 0.764 / 0.774 |
| capsule | 0.980 / 0.897 / 0.969 / 0.961 / 0.950 / 0.968 / 0.970 | 0.894 / 0.913 / 0.863 / 0.909 / 0.840 / 0.815 / 0.764 |
| carpet | 0.994 / 0.970 / 0.982 / 1.000 / 1.000 / 1.000 / 0.999 | 0.907 / 0.911 / 0.863 / 0.919 / 0.910 / 0.938 / 0.942 |
| grid | 1.000 / 0.994 / 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | 0.945 / 0.939 / 0.942 / 0.943 / 0.948 / 0.956 / 0.952 |
| hazelnut | 0.991 / 0.934 / 0.943 / 0.987 / 0.979 / 0.989 / 0.995 | 0.951 / 0.954 / 0.940 / 0.948 / 0.923 / 0.905 / 0.944 |
| leather | 1.000 / 0.991 / 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | 0.925 / 0.888 / 0.918 / 0.939 / 0.850 / 0.928 / 0.943 |
| metal_nut | 1.000 / 0.983 / 0.998 / 1.000 / 1.000 / 1.000 / 1.000 | 0.931 / 0.895 / 0.876 / 0.928 / 0.852 / 0.906 / 0.885 |
| pill | 0.981 / 0.955 / 0.977 / 0.967 / 0.952 / 0.936 / 0.977 | 0.940 / 0.937 / 0.905 / 0.944 / 0.916 / 0.814 / 0.870 |
| screw | 0.903 / 0.948 / 0.886 / 0.920 / 0.911 / 0.876 / 0.932 | 0.757 / 0.882 / 0.782 / 0.844 / 0.898 / 0.597 / 0.716 |
| tile | 1.000 / 0.997 / 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | 0.764 / 0.763 / 0.835 / 0.749 / 0.718 / 0.756 / 0.771 |
| toothbrush | 0.925 / 0.964 / 0.919 / 0.931 / 0.944 / 0.953 / 0.947 | 0.909 / 0.931 / 0.811 / 0.911 / 0.867 / 0.861 / 0.888 |
| transistor | 0.959 / 0.905 / 0.997 / 0.995 / 0.954 / 1.000 / 0.992 | 0.746 / 0.684 / 0.925 / 0.884 / 0.719 / 0.860 / 0.807 |
| wood | 0.988 / 0.835 / 0.995 / 0.990 / 0.996 / 0.992 / 0.997 | 0.890 / 0.665 / 0.902 / 0.891 / 0.865 / 0.881 / 0.895 |
| zipper | 0.999 / 0.997 / 0.999 / 0.998 / 0.999 / 1.000 / 0.999 | 0.834 / 0.906 / 0.916 / 0.888 / 0.864 / 0.910 / 0.897 |

* **Stop rule: stop.** No primary setting clears 0.984 image AUROC or 0.899 AUPRO; all
  three are below kNN on image AUROC. The released RAE DiT, fine-tuned with its own
  objective and used generatively, does not beat frozen-token kNN.
* **Sampling adds nothing.** For the random-init arm, single step, 4 draws, 50-step ODE
  and the density score all land at 0.977-0.982 image AUROC; for the pretrained arm ODE
  is worse than one step (0.931 vs 0.941). One velocity evaluation carries the signal,
  at 1/12 of the ODE's cost.
* **RAE's decoder is not a scoring path.** Reading the same restorations through the
  decoder (`dec_diff`) costs 0.17-0.33 image AUROC against reading them in latent space.
* **The released DiT's density alone is not an anomaly signal** (`fm_ref_avg` 0.688).
* **The ImageNet-pretrained DiT gives no benefit.** At the same lr, J5 from scratch
  matches J5 from the released DiT (0.977 vs 0.973; the reference predates the spike
  guard). In arm A the pretrained model reaches the lower validation flow-matching loss
  in every category yet detects worse (`fm_err_avg` 0.939 vs 0.977); `fm_ratio` recovers
  most of that gap for the pretrained arm (0.975) and changes nothing for the random one.
  The arm A comparison also changes lr (2e-5 vs 1e-4) and EMA (the pretrained arm's plain
  EMA keeps ~13% of the released weights), so "the prior hurts" is not established;
  `PLAN=confirm` separates them.
* **A random-init latent flow-matching model ties kNN on image AUROC (0.982 vs 0.979,
  6 wins / 4 losses) and is ahead on AUPRO (+0.023 at t = 0.5).** About 81% of the summed
  per-category AUPRO gain comes from transistor (+0.138), screw (+0.087) and zipper
  (+0.054); 6 of the other 12 categories are within ±0.005 of kNN. Single seed: under
  the rule this counts only after seeds 1 and 2 (`PLAN=confirm`).
* The best image AUROC overall, 0.989 (J5_scratch_lr1e4, `fuse_disc`), comes from a
  discriminative restorer trained on synthetic anomalies, not from generative use.

**`PLAN=confirm`: confirming the closing test** (job 222110; design by the research
advisor after job 214507). The topic is closed by the stop rule. Before the write-up,
two of its claims need checking:

| Run | Seed | Question |
|---|---|---|
| `A_scratch_lr1e4` | 1, 2 | Does the random-init AUPRO gain over kNN hold beyond seed 0? |
| `A_pretrained_lr1e4` | 0 | The released DiT on the scratch recipe (lr 1e-4 → 1e-5, warm-up EMA): is the pretrained-vs-scratch gap initialisation, or lr / EMA? |

Each GPU runs all three runs on its own categories (4 / 4 / 4 / 3). Evaluation is
narrower than `PLAN=closing`: `latent_cos` for `single` and `multi` (4 draws) at
t ∈ {0.5, 0.7}, plus the density scores at t ∈ {0.1, ..., 0.9}; no ODE, no `dec_diff`.
Pre-declared setting: `multi`, t = 0.7, `latent_cos`, blur σ = 4.

* `A_scratch_lr1e4` passes if the 3-seed mean AUPRO over 15 categories is ≥ 0.899 and each
  of seeds 1 and 2 is ≥ 0.894. Then the claim is "flow matching from scratch in RAE's
  latent space improves localization over kNN at equal image AUROC"; otherwise "it ties
  kNN". Report the mean with and without transistor, screw and zipper.
* `A_pretrained_lr1e4` within 0.005 image AUROC and 0.01 AUPRO of `A_scratch_lr1e4`
  seed 0: the closing-test gap was the recipe and the initialisation is irrelevant.
  Still below: the ImageNet prior hurts. Either way, the pretrained DiT gives no benefit.

```bash
PLAN=confirm sbatch --exclude=yagi39 slurm_dit_iad.sh
```

About 20 h. Results join `results_dit_iad_closing/` (seed directories), checkpoints under
`/po1/rakhimov/training/rae_dit_iad_closing` (deleted after evaluation).

**Job 222110 (`PLAN=confirm`).** All three `A_scratch_lr1e4` seeds finished 4,000 steps in
all 15 categories, and the spike guard never fired. `A_pretrained_lr1e4` was unstable from
the released weights at lr 1e-4:
* the guard skipped steps in 13 categories;
* 7 categories (transistor, wood, pill, grid, screw, carpet, metal_nut) rolled back once
  and ran at half lr from then on;
* zipper diverged (non-finite gradients, 6 rollbacks) and was stopped, so it has no
  result.

Pre-declared setting (`multi`, t = 0.7, `latent_cos`, blur σ = 4), 15-category means,
image AUROC / pixel AUROC / AUPRO:

| Arm | 15 categories | AUPRO without transistor, screw, zipper |
|---|---|---|
| kNN, frozen 16×16 tokens | 0.979 / 0.956 / 0.879 | 0.904 |
| A_scratch_lr1e4 seed 0 | 0.982 / 0.966 / 0.907 | 0.915 |
| A_scratch_lr1e4 seed 1 | 0.981 / 0.966 / 0.906 | 0.914 |
| A_scratch_lr1e4 seed 2 | 0.981 / 0.966 / 0.905 | 0.914 |
| **A_scratch_lr1e4, 3-seed mean** | **0.981 / 0.966 / 0.906** | **0.914** |

The seed sd of the 15-category mean is 0.0006 (image AUROC) and 0.0010 (AUPRO). Other
settings, all three seeds (image AUROC / AUPRO):

| Setting | All three seeds |
|---|---|
| multi, t = 0.5 | 0.981 / 0.900-0.902 |
| single, t = 0.5 | 0.980-0.981 / 0.900-0.902 |
| fm_err_avg | 0.977 / 0.890-0.891 |
| fm_ratio_avg | 0.978-0.979 / 0.882-0.883 |

Pretrained vs scratch on the same recipe, 14 categories (zipper excluded), image AUROC /
AUPRO:

| Setting | A_pretrained_lr1e4 | A_scratch_lr1e4 seed 0 | A_guard (pretrained, lr 2e-5) | kNN |
|---|---|---|---|---|
| multi, t = 0.7, latent_cos | 0.963 / 0.890 | 0.981 / 0.909 | 0.918 / 0.845 | 0.978 / 0.882 |
| multi, t = 0.5, latent_cos | 0.975 / 0.896 | 0.980 / 0.903 | 0.947 / 0.865 | 0.978 / 0.882 |
| single, t = 0.5, latent_cos | 0.976 / 0.892 | 0.980 / 0.903 | 0.937 / 0.855 | 0.978 / 0.882 |
| fm_err_avg | 0.964 / 0.899 | 0.976 / 0.891 | 0.935 / 0.875 | 0.978 / 0.882 |
| fm_ratio_avg | 0.977 / 0.876 | 0.978 / 0.883 | 0.973 / 0.882 | 0.978 / 0.882 |

Per category, pre-declared setting: kNN; A_scratch_lr1e4 seeds 0 / 1 / 2;
A_pretrained_lr1e4. Columns are image AUROC | AUPRO:

| Category | kNN | A_scratch_lr1e4 seeds 0 / 1 / 2 | A_pretrained_lr1e4 |
|---|---|---|---|
| bottle | 1.000 \| 0.925 | 1.000 / 1.000 / 1.000 \| 0.942 / 0.940 / 0.940 | 1.000 \| 0.938 |
| cable | 0.967 \| 0.864 | 0.978 / 0.977 / 0.975 \| 0.905 / 0.906 / 0.904 | 0.968 \| 0.891 |
| capsule | 0.980 \| 0.894 | 0.962 / 0.964 / 0.965 \| 0.914 / 0.915 / 0.913 | 0.961 \| 0.912 |
| carpet | 0.994 \| 0.907 | 0.998 / 0.999 / 0.998 \| 0.921 / 0.922 / 0.919 | 0.978 \| 0.866 |
| grid | 1.000 \| 0.945 | 1.000 / 1.000 / 1.000 \| 0.947 / 0.946 / 0.946 | 0.997 \| 0.934 |
| hazelnut | 0.991 \| 0.951 | 0.987 / 0.988 / 0.983 \| 0.951 / 0.952 / 0.950 | 0.955 \| 0.953 |
| leather | 1.000 \| 0.925 | 1.000 / 1.000 / 1.000 \| 0.942 / 0.939 / 0.939 | 1.000 \| 0.939 |
| metal_nut | 1.000 \| 0.931 | 1.000 / 1.000 / 1.000 \| 0.927 / 0.924 / 0.925 | 0.996 \| 0.924 |
| pill | 0.981 \| 0.940 | 0.970 / 0.968 / 0.966 \| 0.947 / 0.947 / 0.945 | 0.949 \| 0.947 |
| screw | 0.903 \| 0.757 | 0.918 / 0.905 / 0.917 \| 0.826 / 0.823 / 0.818 | 0.934 \| 0.869 |
| tile | 1.000 \| 0.764 | 1.000 / 1.000 / 1.000 \| 0.769 / 0.769 / 0.769 | 1.000 \| 0.794 |
| toothbrush | 0.925 \| 0.909 | 0.931 / 0.925 / 0.928 \| 0.912 / 0.909 / 0.910 | 0.975 \| 0.938 |
| transistor | 0.959 \| 0.746 | 0.997 / 0.997 / 0.995 \| 0.914 / 0.912 / 0.907 | 0.914 \| 0.762 |
| wood | 0.988 \| 0.890 | 0.991 / 0.990 / 0.990 \| 0.903 / 0.901 / 0.902 | 0.855 \| 0.794 |
| zipper | 0.999 \| 0.834 | 0.995 / 0.997 / 0.995 \| 0.882 / 0.884 / 0.881 | diverged |

Against kNN, the 3-seed mean of A_scratch_lr1e4 (margin 0.005):
* image AUROC: 3 wins, 2 losses (capsule −0.017, pill −0.013);
* AUPRO: 10 wins, 1 loss (metal_nut −0.005);
* transistor, screw and zipper carry about 69% of the summed per-category AUPRO gain.

* **Claim (a) passes.** The 3-seed mean AUPRO is 0.906 (criterion ≥ 0.899), and seeds 1
  and 2 score 0.906 and 0.905 (≥ 0.894 each). For the write-up: a flow-matching DiT
  trained from scratch per category in RAE's DINOv2-B latent space, scored by the cosine
  distance between the input latent and its one-step denoised estimate (t = 0.7, 4 draws),
  improves localization over kNN on the same frozen tokens:
  * AUPRO 0.906 ± 0.001 vs 0.879;
  * pixel AUROC 0.966 vs 0.956;
  * image AUROC 0.981 vs 0.979, a tie (capsule and pill lose).

  Caveats:
  * About 69% of the AUPRO gain is in transistor, screw and zipper. Without them it is
    +0.011 (0.914 vs 0.904), about 10 seed sd, with 7 wins and 1 loss among those 12 categories.
  * The setting was chosen on seed 0's test metrics, so seeds 1 and 2 show robustness to
    the training seed but are not a selection-free estimate. `multi` t = 0.5 and `single`
    t = 0.7 also clear 0.899.
  * The seed sd covers only the training seed, on one dataset.
* **Claim (b): the pretrained DiT gives no benefit; "the prior hurts" is not
  established.** By the letter of the rule the result is "still below": −0.018 image
  AUROC and −0.019 AUPRO on 14 categories. But the arm did not run the matched recipe.
  Initialising from the released ImageNet DiT helped under neither recipe tried, against
  scratch 0.981 / 0.909 on the same 14 categories:
  * lr 2e-5 (A_guard): 0.918 / 0.845;
  * the scratch recipe at lr 1e-4: 0.963 / 0.890.

  At lr 1e-4 the pretrained weights were also much harder to optimise: 7 rollbacks and
  one divergence, against none in three scratch seeds. With one seed, a missing category
  and this instability, harm from the prior can't be separated from optimisation failure.
  Rollback does not track the deficit either: the largest losses (wood, carpet,
  transistor) rolled back, but so did screw, where the pretrained arm wins (AUPRO 0.869
  vs 0.826), and pill, where it ties. The pretrained arm's one lead is `fm_err_avg` AUPRO,
  0.899 vs 0.891, at lower image AUROC (0.964 vs 0.976).
* **Reading (hypothesis, not tested).** The pretrained DiT reaches the lower
  flow-matching loss but detects worse. A better general denoiser may also restore
  anomalous tokens faithfully, which shrinks the input-to-denoised gap the score reads.
  The less of the prior survives (lr 2e-5, then lr 1e-4, then scratch), the better the
  detection, though EMA and instability confound that ordering. The released DiT alone is
  near-useless (0.69 / 0.63). What RAE contributes to anomaly detection is its latent space
  and flow-matching recipe, not its ImageNet generative weights.
* **Topic closed; next is the write-up** (research advisor). One optional run would
  settle "the prior hurts". The advisor does not recommend it:
  * arms A_pretrained_lr5e5 and A_scratch_lr5e5, seed 0, all 15 categories;
  * the same recipe at lr 5e-5 → 5e-6;
  * void if the pretrained arm rolls back or aborts.

**`PLAN=multiclass`: the surviving method in the unified setting** (not run yet; design by
the research advisor). In the unified setting, as in UniAD, one model is trained on the
normal images of all 15 categories. It gets no category label at training or test time;
the DiT always receives the null class. It is evaluated per category and reported as the
15-category mean. Sampling is uniform over the pooled images: balancing by category would
use category labels.

| GPU | Run | Steps |
|---|---|---|
| 0 | `A_scratch_joint` seed 0 (G-scratch, one joint model) | 60,000 (= 15 × 4,000) |
| 1 | `A_scratch_joint` seed 1 | 60,000 |
| 2 | `A_scratch_joint_long` seed 0 (is the joint model budget-limited?) | 100,000 |
| 3 | `knn_unified`, then `J5_scratch_joint` seed 0 (R-scratch, exploratory) | 60,000 |

* **Configs:** `A_scratch_lr1e4` / `J5_scratch_lr1e4` with `scope: joint`, decay over the
  full run, 2,000 warm-up steps, and validation and checkpoints every 2,000 steps. Every
  other setting is unchanged. Joint checkpoints keep the optimizer state, so they are
  resumable: about 27 GB per run, up to about 110 GB while all four runs train.
* **`knn_unified`:** one bank of all 15 categories' train tokens (about 0.93 M), k = 1,
  same map and metrics as `knn_frozen`. Each row adds `xcat_frac_good` and
  `xcat_frac_bad`: how often a test token's nearest neighbour comes from another category.
* **`run_dit_iad.sh`:** a config with `scope: joint` is now trained once on all categories
  and evaluated per category from `joint_best.pt`, unless `SCOPE` is set explicitly.
  Before this change the runner forced `per_category`.

Pre-declared readout:
* **Setting:** `A_scratch_joint`, mean of seeds 0 and 1, `multi` (4 draws), t = 0.7,
  `latent_cos`, blur σ = 4, 15-category mean.
* **Secondary:** everything else, including the long run and J5. Report AUPRO with and
  without transistor, screw and zipper.
* A seed with 3 or more rollbacks, or a divergence, is reported as void, not rescued.

**(a) Drop against per-category G-scratch (0.981 / 0.906):**
* image AUROC ≥ 0.971 and AUPRO ≥ 0.896: "transfers to the unified setting without
  material loss";
* either drop 0.010–0.030: "degrades moderately";
* either drop above 0.030: "does not transfer; a one-class method".

**(b) Against `knn_unified`:**
* mean AUPRO ≥ kNN + 0.010, each seed ≥ +0.005, and image AUROC ≥ kNN − 0.005: "the
  localization advantage over kNN holds in multi-class";
* AUPRO within ±0.010: "ties unified kNN";
* AUPRO below −0.010, or image AUROC below −0.005: "unified kNN is better".

"Works in multi-class" means (a) is not the third outcome and (b) is the first. The long
run is diagnostic only: a gain of 0.005 AUPRO or more over the 60k run at seed 0 means
"budget-limited". Published unified results (UniAD, DiAD, MambaAD, Dinomaly) are context,
not a ranking: they use other resolutions and protocols, and our t and score were chosen
on per-category test metrics.

```bash
PLAN=multiclass sbatch --exclude=yagi39 slurm_dit_iad.sh
```

About 30 h; GPU 2 (100k steps) finishes last. Results go to `results_dit_iad_multiclass/`
(`seed0/`, `seed1/`, and `per_category/knn/knn_unified/`). Checkpoints go under
`/po1/rakhimov/training/rae_dit_iad_multiclass` and are deleted after evaluation.

**`PLAN=dropflow`: Dinomaly's dropout as a generative forward process** (not run yet;
design by the research advisor). Dinomaly (Guo et al., CVPR 2025) uses dropout in a feature
bottleneck as its only corruption. That is reconstruction: the rate is fixed (about 0.2)
and the input is clean at test time. Copied literally into RAE it would be one more
restorer, which does not bear on the generative question. Here the dropout rate becomes
the time variable instead: z_t = m ⊙ z0 with m ~ Bernoulli(1 − t), t ~ U(0, 1), and no
1/(1 − t) rescale. The DiT, conditioned on t, predicts z0 directly (x0-prediction, plain
MSE). That makes it the absorbing-state / cold-diffusion analogue of G-scratch.

* **Config:** `A_dropflow_scratch` is `A_scratch_lr1e4` with only the forward process
  changed: from scratch, lr 1e-4, 4000 steps, the spike guard, null labels. G-scratch draws
  t from the official warped logit-normal; this arm draws t uniformly, since the keep
  probability should be uniform.
* **Pilot:** carpet, grid, hazelnut, screw and transistor, at seeds 0 and 1 (10 runs).
* **Eval:**
  * `latent_cos` in `single`, `multi` (4 masks) and `clean` modes, at t ∈ {0.2, 0.5, 0.7,
    0.9}, blur σ ∈ {0, 2, 4, 8}.
  * Element and whole-token masks (`--drop-unit`).
  * `clean` is the Dinomaly-like readout: no mask, the DiT conditioned at t.
  * `ode`, `fm` and `dec_diff` do not apply to dropout.
* **Primary readout (pre-declared):** `multi`, t = 0.7, element masks, blur σ = 4.
  * Promote to 15 categories × 3 seeds only if the mean AUPRO and mean image AUROC are
    both ≥ G-scratch − 0.005, on the same 5 categories and seeds. The reference is
    `A_scratch_lr1e4` seeds 0 and 1, already on disk.
  * Otherwise one paragraph here, and closed: Dinomaly's noise does not transfer to
    last-layer RAE latents.
  * The advisor's prior is about 15% to match G-scratch and about 35% to beat kNN on
    AUPRO. The reasons: the model can copy the input at a mild rate, and last-layer
    DINOv2 tokens are globally mixed.
  * The other settings are secondary. Their best values are not a result.

```bash
PLAN=dropflow sbatch --exclude=yagi39 slurm_dit_iad.sh
```

About 5–6 h; GPUs 0 and 1 have three runs each. Results go to `results_dit_iad_dropflow/`.
Checkpoints go under `/po1/rakhimov/training/rae_dit_iad_dropflow` and are deleted after
evaluation.

**Jobs 232898 (`PLAN=multiclass`) and 232899 (`PLAN=dropflow`): partial.** The two jobs ran
at the same time and filled the checkpoint disk (`/po1`). Every failure is a checkpoint
write. Training was stable everywhere: 0 rollbacks, 0 skipped steps, about 1 s/step. One
slim checkpoint (dropout flow, seed 1 transistor) was written truncated without an error
and failed only when loaded at eval.

*Multi-class (interim):*
* **Unified kNN:** 0.9788 / 0.9556 / 0.8787, against per-category 0.9791 / 0.9557 /
  0.8788. A test token's nearest neighbour comes from another category 0.0% of the time
  on good images, and 0.5% on anomalous ones (at most 1.6%, tile). DINOv2 last-layer
  tokens separate the categories, so a memory bank loses nothing in the unified setting.
  Criterion (b) becomes: mean AUPRO ≥ 0.889, each seed ≥ 0.884, image AUROC ≥ 0.974.
  Criterion (a) is unchanged (0.971 / 0.896).
* **J5 joint (exploratory, seed 0, 60k steps):**
  * `latent_cos` 0.957 / 0.877 / 0.716, against per-category 0.985 / 0.952 / 0.863;
  * `fuse_disc` 0.947 / 0.899 / 0.743, against 0.989 / 0.969 / 0.882.
  * AUPRO drops by 0.14–0.15: the restorer does not transfer to one label-free model at
    60k steps. It is a different arm and changes nothing in the G-scratch readout.
* **Joint G-scratch (primary):** no data. All three runs died at step 4000 on the full
  disk, and their partial logs are discarded. They are rerun with slim checkpoints and the
  recipe unchanged. The long run is diagnostic: if it hits the time limit it is reported
  "not obtained", with no shortened rerun.

*Dropout flow (provisional until 10/10): not promoted.* Four runs were lost to the disk
before any evaluation and are being rerun with the same seeds: seed 0 carpet, grid and
hazelnut, and seed 1 transistor. Primary readout (`multi`, t = 0.7, element masks,
blur 4), against G-scratch on the same (category, seed):

| Category, seed | Dropout flow | G-scratch |
|---|---|---|
| carpet, 1 | 0.999 / 0.980 / 0.912 | 0.999 / 0.982 / 0.922 |
| grid, 1 | 1.000 / 0.986 / 0.946 | 1.000 / 0.986 / 0.946 |
| hazelnut, 1 | 0.985 / 0.993 / 0.948 | 0.988 / 0.993 / 0.952 |
| screw, 0 | 0.919 / 0.956 / 0.839 | 0.918 / 0.945 / 0.826 |
| screw, 1 | 0.924 / 0.955 / 0.840 | 0.905 / 0.942 / 0.823 |
| transistor, 0 | 0.993 / 0.956 / 0.833 | 0.997 / 0.955 / 0.914 |
| **mean of 6** | **0.970 / 0.971 / 0.886** | **0.968 / 0.967 / 0.897** |

* **Against the bar:** image AUROC matches. AUPRO is −0.011 against a bar of −0.005, and
  the whole deficit is transistor; without it, 0.897 vs 0.894. To reach the bar, the 4
  missing runs would need a summed AUPRO gain of +0.015. Their seed-1 counterparts were
  at −0.014 in total, and transistor seed 0 at −0.081.
* **Secondary readouts (mean of the same 6 runs, blur 4):**

| Readout | Result |
|---|---|
| `clean` (no mask, conditioned at t) | 0.972 / 0.973 / 0.880 at every t ∈ {0.2, 0.5, 0.7, 0.9} |
| element-mask `multi` | AUPRO 0.880 / 0.883 / 0.886 / 0.887 at the same t |
| whole-token masks | AUPRO 0.60–0.80, image AUROC about 0.8 |

* **Reading (interpretation, not tested):** the model behaves as a restorer, not a
  generative process. The time conditioning is ignored, and masking adds only +0.006
  AUPRO. Element dropout leaves each 768-d token recoverable from its own surviving
  elements, so context is likely not needed. When context is needed (whole-token masks),
  it collapses. Expected verdict: Dinomaly's noise does not transfer to last-layer RAE
  latents.

**`PLAN=mcrerun`: the rerun after the full disk** (recipe unchanged). Old checkpoints were
cleared from `/po1` (about 185 GB). The discarded step-4000 logs of the three dead joint
runs are in `results_dit_iad_multiclass/discarded_job232898/`.

| GPU | Run |
|---|---|
| 0 | `A_scratch_joint` seed 0 |
| 1 | `A_scratch_joint` seed 1 |
| 2 | `A_scratch_joint_long` seed 0 |
| 3 | The 4 missing `A_dropflow_scratch` runs: seed 0 carpet, grid, hazelnut; seed 1 transistor |

GPUs 0–2 use the multiclass evaluation and GPU 3 the dropflow evaluation, with results in
the same folders as before.

* **Slim joint checkpoints:** `training.slim_checkpoints: true` saves the best checkpoint
  without optimizer state (about 3.4 GB instead of 9 GB) and keeps no resumable `last`.
  60k steps take about 21 h, so no resume is needed. If the 100k run hits the time limit,
  it is reported "not obtained", with no shortened rerun.
* **Checked writes:** every checkpoint is read back (its zip directory) before it replaces
  the previous one, and a failed write removes its tmp file.
* **Free-space check:** the job refuses to start with less than `MIN_FREE_GB` (60) free
  under any checkpoint root. Peak use is about 25 GB.
* Run nothing else on `/po1` at the same time.

```bash
PLAN=mcrerun sbatch --exclude=yagi39 slurm_dit_iad.sh
```

About 35 h plus evaluation (the 100k run); the joint runs at 60k about 21 h plus
evaluation; GPU 3 about 6 h.
