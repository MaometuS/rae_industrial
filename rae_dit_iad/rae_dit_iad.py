#!/usr/bin/env python3
"""RAE + original DiT for industrial anomaly detection (IAD).

Trains the official RAE DiT (DiT-DH-XL) on MVTec AD *normal* images with one
of three objectives — the original flow-matching loss (Experiment A), an
image-space L1 loss through the frozen/fine-tuned RAE decoder (Experiments
B/C), or a configurable hybrid (D/E) — and evaluates reconstruction-based
anomaly localization (pixel AUROC / AP / AUPRO, image AUROC / AP).

Experiments F/G add the ``adaptor:`` block: a small feature adaptor (SimpleNet
style, or ``mlp``/``linear``/``conv1x1``/``affine``) inserted between the frozen
encoder and the DiT/decoder, see ``iad/adaptor.py``.

Subcommands
-----------
``train``
    ``python rae_dit_iad.py train --config configs/B_image_l1.yaml \
        --mvtec-root $MVTEC_ROOT --out results_dit_iad --categories carpet screw``
``eval``
    ``python rae_dit_iad.py eval --config configs/B_image_l1.yaml \
        --mvtec-root $MVTEC_ROOT --out results_dit_iad --categories carpet screw \
        --mode single --t 0.5``

    With ``--config`` the checkpoints are resolved in
    ``<out>/<experiment.id>/`` (the layout ``train`` writes); otherwise pass
    ``--ckpt`` explicitly.

Everything model-side is delegated to the official RAE repo (see
``iad.models``); metrics and MVTec loading come from ``latent_draem``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
# shared utilities live in the sibling latent_draem/ directory (project
# convention: the directory itself is the import root, see rae_recon_ablation.py)
_LATENT_DRAEM_DIR = HERE.parent / "latent_draem"
if str(_LATENT_DRAEM_DIR) not in sys.path:
    sys.path.insert(0, str(_LATENT_DRAEM_DIR))

from latent_draem import PILOT_CATEGORIES, aupro, evaluate_maps, load_rgb, seed_all  # noqa: E402
from iad import datasets as DSET  # noqa: E402
from iad import adaptor as A  # noqa: E402
from iad import disc as DS  # noqa: E402
from iad import core, models as M  # noqa: E402
from iad import infer as I  # noqa: E402
from iad import train as T  # noqa: E402

ALL_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor",
    "wood", "zipper",
]

IMAGE_AGGS = ("mean", "max", "top1")


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

def load_experiment_config(path: Path) -> Dict[str, Any]:
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(str(path))
    cfg = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(cfg, dict)
    return cfg


def _parse_categories(spec) -> List[str]:
    """Accept ``"all"``, ``"pilot"``, comma lists, or multiple CLI tokens."""
    if not spec:
        return list(ALL_CATEGORIES)
    items = [spec] if isinstance(spec, str) else list(spec)
    out: List[str] = []
    for item in items:
        for tok in str(item).split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok == "all":
                out.extend(ALL_CATEGORIES)
            elif tok == "pilot":
                out.extend(PILOT_CATEGORIES)
            elif tok == "loco":
                out.extend(DSET.LOCO_CATEGORIES)
            elif tok == "ad2":
                out.extend(DSET.AD2_CATEGORIES)
            else:
                out.append(tok)
    return list(dict.fromkeys(out))  # dedupe, keep order


# ---------------------------------------------------------------------------
# train command
# ---------------------------------------------------------------------------

def cmd_train(args: argparse.Namespace) -> None:
    cfg = load_experiment_config(Path(args.config))
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.scope is not None:
        cfg["scope"] = args.scope
    if args.lambda_fm is not None:
        cfg["experiment"]["lambda_fm"] = float(args.lambda_fm)
    if args.noise_sigma is not None:
        sig = [float(v) for v in args.noise_sigma]
        cfg.setdefault("noise", {})["sigma"] = sig[0] if len(sig) == 1 else sig
    if args.lambda_latent is not None:
        cfg["experiment"]["lambda_latent"] = float(args.lambda_latent)
    if args.sdpa is not None:
        cfg["training"]["sdpa"] = str(args.sdpa)
    if args.grad_accum is not None:
        cfg["training"]["grad_accum_steps"] = int(args.grad_accum)
    if args.no_ema:
        cfg["training"]["use_ema"] = False
    if args.grad_checkpoint is not None:
        cfg["training"]["grad_checkpoint"] = bool(args.grad_checkpoint)
    if args.ema_device is not None:
        cfg["training"]["ema_device"] = str(args.ema_device)
    if args.adaptor is not None:
        cfg.setdefault("adaptor", {})["type"] = str(args.adaptor)
    if args.adaptor_rank is not None:
        cfg.setdefault("adaptor", {})["rank"] = int(args.adaptor_rank)
    seed = int(cfg.get("seed", 0))

    rae_root = M.setup_rae_root(Path(args.rae_root))
    device = _device(args.device)
    categories = _parse_categories(args.categories)
    out = Path(args.out) / cfg["experiment"]["id"]
    out.mkdir(parents=True, exist_ok=True)
    # checkpoints (heavy) may live elsewhere: <ckpt-dir>/<exp_id>/
    ck = Path(args.ckpt_dir) / cfg["experiment"]["id"] if args.ckpt_dir else out
    ck.mkdir(parents=True, exist_ok=True)
    if not args.resume and not args.keep_results:
        # A fresh training invalidates the previous run's results. Eval skips rows
        # it already has (same ckpt name / mode / t / score), so old rows would
        # silently shadow the new model's: move them (and old checkpoints, so a
        # crashed run can never be evaluated with a stale one) out of the way.
        # --keep-results: a later category of the same run (train/eval/delete
        # one category at a time) -- keep the rows of the earlier categories.
        stamp = time.strftime('%Y%m%d-%H%M%S')
        for d, names in ((out, ("results.csv", "per_image.csv", "report.md",
                                "metrics.jsonl", "viz", "summary.json")), (ck, ())):
            old = [p for p in sorted(d.iterdir()) if p.name in names or p.suffix == ".pt"]
            if old:
                arch = d / f"previous_{stamp}"
                arch.mkdir(exist_ok=True)
                for p in old:
                    p.rename(arch / p.name)
                print(f"[train] fresh run: moved {len(old)} files of the previous run "
                      f"to {arch}", flush=True)

    with (out / "args.json").open("w") as f:
        json.dump({k: str(v) if isinstance(v, Path) else v
                   for k, v in vars(args).items()}, f, indent=2, default=str)
    with (out / "config.resolved.json").open("w") as f:
        json.dump(cfg, f, indent=2, default=str)

    summary = T.train(
        cfg=cfg,
        rae_root=rae_root,
        mvtec_root=Path(args.mvtec_root),
        out_dir=out,
        ckpt_dir=ck,
        device=device,
        categories=categories,
        seed=seed,
        scope=str(cfg.get("scope", "joint")),
        steps=args.steps,
        batch_size=args.batch_size,
        resume=Path(args.resume) if args.resume else None,
    )
    with (out / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))


# ---------------------------------------------------------------------------
# eval command
# ---------------------------------------------------------------------------

def _device(spec: Optional[str]) -> torch.device:
    if spec:
        return torch.device(spec)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_ckpt(out_dir: Path, spec: Optional[str], category: str, which: str) -> Path:
    """``which`` is ``best`` or ``last``.  Per-category ckpts win over joint."""
    if spec:
        p = Path(spec)
        if not p.is_absolute() and not p.exists():
            cand = out_dir / p
            if cand.exists():
                p = cand
        if not p.exists():
            raise FileNotFoundError(f"checkpoint not found: {p}")
        return p
    for name in (f"{category}_{which}.pt", f"joint_{which}.pt"):
        p = out_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"no checkpoint found in {out_dir} (looked for {category}_{which}.pt / joint_{which}.pt)")


def _build_models_from_ckpt(ckpt_path: Path, rae_root: Path, device: torch.device):
    """Instantiate RAE + DiT; weights come from *our* checkpoint (not the official one)."""
    state = T.load_checkpoint(ckpt_path, mmap=True)
    for k in ("optimizer", "scheduler", "rng"):  # training-only: never needed for eval
        state.pop(k, None)
    cfg = state["config"]
    sections = M.load_official_sections(cfg["rae_config"], rae_root,
                                        cfg.get("rae_config_overrides"))
    rae_cfg, stage2_cfg, misc_cfg = M._to_dict(sections[0]), M._to_dict(sections[1]), M._to_dict(sections[5])
    misc = M._to_dict(misc_cfg)

    grid = cfg.get("latent_grid")  # re-grid before loading a checkpoint trained on it
    rae = M.build_rae(rae_root, rae_cfg, device,
                      require_decoder_ckpt=not cfg.get("allow_random_decoder", False),
                      grid=grid)
    M.freeze_encoder(rae)
    M.freeze_decoder(rae)
    dit = M.build_dit(stage2_cfg, rae_root, device, require_ckpt=False, grid=grid)
    if state.get("model") is not None:
        dit.load_state_dict(state["model"], strict=True)
    elif state.get("ema") is None:
        raise ValueError(f"{ckpt_path}: checkpoint holds neither raw nor EMA DiT weights")

    use_ema = bool(cfg.get("training", {}).get("use_ema", True)) and state.get("ema") is not None
    if use_ema:
        dit.load_state_dict(state["ema"], strict=True)
    if state.get("decoder") is not None:
        rae.decoder.load_state_dict(state["decoder"], strict=True)

    # feature adaptor (experiments F/G): same config as training, EMA weights
    # preferred -- inference corrupts/decodes in the *adapted* latent space.
    adaptor = A.build_adaptor(cfg.get("adaptor"),
                              dim=M.latent_dim_from_misc(misc, cfg), device=device)
    if adaptor is not None:
        ad_state = state.get("ema_adaptor") if use_ema else None
        if ad_state is None:
            ad_state = state.get("adaptor")
        if ad_state is None:
            raise RuntimeError(
                f"checkpoint {ckpt_path} has adaptor type '{adaptor.type}' but no "
                "adaptor weights; was it trained without one?")
        adaptor.load_state_dict(ad_state, strict=True)
        adaptor.eval()
    # DRAEM discriminative head (SimpleNet arms): EMA weights preferred, paired
    # with the EMA DiT exactly as at validation
    disc = DS.build_discriminator(cfg.get("discriminator"),
                                  dim=M.latent_dim_from_misc(misc, cfg), device=device)
    if disc is not None:
        ds_state = state.get("ema_disc") if use_ema else None
        if ds_state is None:
            ds_state = state.get("disc")
        if ds_state is None:
            raise RuntimeError(f"checkpoint {ckpt_path} enables a discriminator but "
                               "stores no discriminator weights")
        disc.load_state_dict(ds_state, strict=True)
        disc.eval()
    dit.eval()
    return rae, dit, misc, cfg, state, use_ema, adaptor, disc


def cmd_eval(args: argparse.Namespace) -> None:
    device = _device(args.device)
    rae_root = M.setup_rae_root(Path(args.rae_root))
    categories = _parse_categories(args.categories)
    out = Path(args.out)
    if args.config:
        base_cfg = load_experiment_config(Path(args.config))
        exp_id = base_cfg["experiment"]["id"]
        # train writes checkpoints to <out>/<exp_id>/; follow that layout
        # unless the user points --ckpt somewhere explicit.
        if args.ckpt is None and (out / exp_id).is_dir():
            out = out / exp_id
    else:
        base_cfg = None
        exp_id = args.exp_id or "unknown"
    out.mkdir(parents=True, exist_ok=True)
    # where checkpoints are looked up: --ckpt-dir/<exp_id>/ if given, else --out
    ck_dir = Path(args.ckpt_dir) / exp_id if args.ckpt_dir else out
    seed = int(args.seed if args.seed is not None
               else (base_cfg.get("seed", 0) if base_cfg else 0))

    # inference defaults: CLI > config `inference:` section > parser hard default
    inf = dict(base_cfg.get("inference", {})) if base_cfg else {}

    def _inf_arg(cli_val, key, default):
        if cli_val is not None:
            return cli_val
        if key in inf:
            return inf[key]
        return default

    def _as_list(v):
        if isinstance(v, (list, tuple)):
            return list(v)
        return [x.strip() for x in str(v).split(",") if x.strip()]

    mode_str = _inf_arg(args.mode, "mode", "single")
    t_str = _inf_arg(args.t, "t", 0.5)
    reps = max(int(_inf_arg(args.repeats, "repeats", 1)), 1)
    ode_steps = int(_inf_arg(args.ode_steps, "ode_steps", 50))
    blur_sigma = float(_inf_arg(args.blur_sigma, "blur_sigma", 4.0))
    score = str(_inf_arg(args.score, "score", "pixel"))

    t_list = [float(v) for v in _as_list(t_str)]
    modes = [str(m).strip() for m in _as_list(mode_str)]

    results_csv = out / "results.csv"
    done = _read_done(results_csv)

    per_image_rows: List[Dict[str, Any]] = []
    new_rows: List[Dict[str, Any]] = []
    model_cache: Dict[str, Any] = {}  # joint runs: one checkpoint for every category
    ref_cache: Dict[str, Any] = {}    # the released DiT (score=fm), built once
    for cat in categories:
        ckpt_path = _resolve_ckpt(ck_dir, args.ckpt, cat, args.ckpt_which)
        if model_cache.get("path") != ckpt_path:  # build once, reuse across categories
            model_cache.clear()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            model_cache["models"] = _build_models_from_ckpt(ckpt_path, rae_root, device)
            model_cache["path"] = ckpt_path
        rae, dit, misc, cfg, state, used_ema, adaptor, disc = model_cache["models"]
        exp_id = str(cfg["experiment"].get("id", exp_id))  # provenance from the ckpt itself
        num_classes = int(misc.get("num_classes", 1000))
        shift = core.time_dist_shift_from_misc(misc)
        corruption = cfg["experiment"].get("corruption", "simplenet")
        cat_modes, cat_t_list, cat_reps = modes, t_list, reps
        if corruption == "simplenet":
            # no test-time noise: t = the checkpoint's training sigma (unless --t
            # is given), and the pass is deterministic, so only mode=single
            if args.t is None:
                cat_t_list = [core.simplenet_cfg(cfg.get("noise", {}))["sigma"]]
            if any(m != "single" for m in modes):
                print(f"[eval/{cat}] corruption=simplenet adds no test noise: evaluating "
                      f"mode=single only (requested {modes})", flush=True)
            cat_modes, cat_reps = ["single"], 1
        if corruption == "dropout":
            skipped = [m for m in modes if m == "ode"]
            if skipped:
                print(f"[eval/{cat}] mode=ode skipped: the dropout path has no ODE "
                      f"({ckpt_path.name})", flush=True)
            cat_modes = [m for m in modes if m != "ode"]
            if not cat_modes:
                continue
        elif "clean" in modes:
            print(f"[eval/{cat}] mode=clean is defined for corruption=dropout only; "
                  f"{ckpt_path.name} is corruption={corruption}: skipped", flush=True)
            cat_modes = [m for m in modes if m != "clean"]
            if not cat_modes:
                continue
        cat_score = score
        if args.score is None and "score" not in inf:  # no --config: follow the ckpt
            cat_score = str(cfg.get("inference", {}).get("score", "pixel"))
        specs = _as_list(cat_score)
        if "fm" in specs and corruption != "flow":
            print(f"[eval/{cat}] score=fm needs a flow-path checkpoint (arm A); "
                  f"{ckpt_path.name} is corruption={corruption}: skipped", flush=True)
            specs = [sp for sp in specs if sp != "fm"]
            if not specs:
                continue
        if corruption == "dropout" and "dec_diff" in specs:
            print(f"[eval/{cat}] dec_diff skipped for corruption=dropout ({ckpt_path.name})",
                  flush=True)
            specs = [sp for sp in specs if sp != "dec_diff"]
            if not specs:
                continue
        # one generative-eval path for both: the dropout checkpoint always takes it (its
        # `clean` mode and mask unit live only there)
        if corruption == "dropout" or (
                corruption == "flow" and (len(specs) > 1 or "fm" in specs or args.blur_sweep)):
            # generative evaluation of a flow-path checkpoint: restoration scores of
            # every (mode, t) setting from shared passes, then the density scores
            flow_specs = [sp for sp in specs if sp in I.FLOW_SCORES]
            for sp in specs:
                if sp != "fm" and sp not in I.FLOW_SCORES:
                    print(f"[eval/{cat}] {sp} skipped: flow-path checkpoints score with "
                          f"{I.FLOW_SCORES} and fm ({ckpt_path.name})", flush=True)
            if flow_specs:
                rows_f, pi_f = _eval_flow(
                    rae, dit, adaptor, cfg, args, flow_specs, cat=cat, ckpt_path=ckpt_path,
                    used_ema=used_ema, exp_id=exp_id, seed=seed, modes=cat_modes,
                    t_values=cat_t_list, reps=cat_reps, ode_steps=ode_steps,
                    num_classes=num_classes, shift=shift, device=device,
                    blur_sigma=blur_sigma, done=done, out_dir=out, corruption=corruption,
                    drop_unit=args.drop_unit if corruption == "dropout" else None)
                new_rows.extend(rows_f)
                per_image_rows.extend(pi_f)
            if "fm" in specs:
                ref_key = (str(cfg["rae_config"]), str(cfg.get("rae_config_overrides")),
                           cfg.get("latent_grid"))
                if ref_cache.get("key") != ref_key:
                    ref_cache.clear()
                    ref_cache["dit"] = _build_reference_dit(cfg, rae_root, device)
                    ref_cache["key"] = ref_key
                fm_t = ([float(v) for v in _as_list(args.fm_t)] if args.fm_t else cat_t_list)
                rows_f, pi_f = _eval_fm(
                    rae, dit, ref_cache["dit"], adaptor, cfg, args, cat=cat,
                    ckpt_path=ckpt_path, used_ema=used_ema, exp_id=exp_id, seed=seed,
                    t_values=fm_t, reps=cat_reps, num_classes=num_classes, device=device,
                    blur_sigma=blur_sigma, done=done)
                new_rows.extend(rows_f)
                per_image_rows.extend(pi_f)
            continue
        # dec_diff through `reconstruct` (noise + sampling modes) is a flow-path score;
        # SimpleNet-path checkpoints get it from the shared-pass path below
        legacy = LEGACY_SCORES + (("dec_diff",) if corruption == "flow" else ())
        multi = (len(specs) > 1 or any(sp not in legacy for sp in specs)
                 or bool(args.blur_sweep))
        if multi:
            if corruption != "simplenet":
                print(f"[eval/{cat}] score variants {specs} need a SimpleNet-path checkpoint "
                      f"(deterministic single pass); {ckpt_path.name} is corruption="
                      f"{corruption}: skipped", flush=True)
                continue
            rows_m, pi_m = _eval_multi(
                rae, dit, adaptor, disc, cfg, args, specs, cat=cat, ckpt_path=ckpt_path,
                used_ema=used_ema, exp_id=exp_id, seed=seed, t=cat_t_list[0],
                num_classes=num_classes, device=device, blur_sigma=blur_sigma, done=done)
            new_rows.extend(rows_m)
            per_image_rows.extend(pi_m)
            continue
        if cat_score == "disc" and (disc is None or DS.is_unet(disc)):
            print(f"[eval/{cat}] score=disc skipped: {ckpt_path.name} has no discriminator "
                  f"(flow-path arm A, or discriminator disabled)", flush=True)
            del rae, dit, adaptor
            continue
        size = int(cfg.get("size", 256))
        esize = int(cfg.get("eval_size", size))  # metric resolution (maps are resized to it)
        seed_all(seed)
        paths, masks, labels, loco, test_entries = _test_set(Path(args.mvtec_root), cat, esize)

        # batched inference (loading lazily per batch to bound memory)
        bs = int(args.batch_size)
        mode0, t0_setting = cat_modes[0], cat_t_list[0]
        maps_all: List[np.ndarray] = []
        recons_uint8: List[np.ndarray] = []
        inputs_uint8: List[np.ndarray] = []
        infer_time = 0.0
        dit_passes = 0
        mode_used = None
        t_used = None
        for start in range(0, len(paths), bs):
            chunk = paths[start:start + bs]
            x = torch.stack([load_rgb(p, size) for p in chunk]).to(device)
            idxs = list(range(start, start + len(chunk)))
            t0 = time.time()
            xhat, maps, meta = I.reconstruct(
                rae, dit, x, idxs,
                mode=mode0, t=t0_setting,
                repeats=cat_reps, ode_steps=ode_steps,
                num_classes=num_classes, corruption=corruption, seed=seed,
                time_dist_shift=shift, adaptor=adaptor, score=cat_score, disc=disc,
            )
            infer_time += time.time() - t0
            dit_passes = meta["dit_passes"]
            mode_used, t_used = meta["mode"], meta["t"]
            maps_all.append(maps.cpu().numpy())
            inputs_uint8.append((x.cpu().permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8))
            recons_uint8.append((xhat.cpu().permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8))

        if not paths:
            continue
        maps_np = _resize_maps(np.concatenate(maps_all, axis=0), esize)
        inputs_np = np.concatenate(inputs_uint8, axis=0)
        recons_np = np.concatenate(recons_uint8, axis=0)

        key_base = dict(exp=exp_id, cat=cat, seed=seed, reps=cat_reps, score=cat_score,
                        ckpt=ckpt_path.name, ema=int(used_ema))
        row = _score_setting(maps_np, masks, labels, esize, blur_sigma, loco=loco)
        if args.save_maps:
            # native-resolution maps for MVTec's official evaluation scripts
            md = Path(args.save_maps) / f"{exp_id}_seed{seed}_{cat_score}"
            n_saved = DSET.save_native_maps(I.blur_maps(maps_np, float(blur_sigma)),
                                            test_entries, md, cat)
            print(f"[eval/{cat}] saved {n_saved} native-resolution maps -> {md}", flush=True)
        row.update(key_base, mode=mode_used, t=t_used,
                   n_images=len(paths),
                   infer_s_per_img=round(infer_time / max(len(paths), 1), 4),
                   dit_passes_per_img=dit_passes)
        sig = _row_sig(row)
        if sig not in done:
            new_rows.append(row)
            done.add(sig)
            per_image_rows.extend(_per_image_rows(
                paths, labels, maps_np, exp_id=exp_id, cat=cat, seed=seed,
                mode=mode_used, t=t_used))
        if int(args.viz) > 0 and esize == size:
            sfx = "" if cat_score == "pixel" else f"_{cat_score}"
            viz_path = out / "viz" / f"{cat}_{exp_id}_{mode_used}_t{t_used}{sfx}.png"
            n_normal = max(1, int(args.viz) // 3)
            I.save_viz(inputs_np, recons_np, maps_np, masks, labels, viz_path,
                       n_normal=n_normal)
        print(f"[eval/{cat}] {ckpt_path.name} mode={mode_used} t={t_used} reps={cat_reps} score={cat_score} "
              f"I-AUROC(max)={row['img_auroc_max']:.4f} P-AUROC={row['px_auroc']:.4f} "
              f"AUPRO={row['aupro']:.4f} ({infer_time / max(len(paths), 1):.3f}s/img)", flush=True)

        # ---- additional (mode, t) settings for sweeps --------------------------
        for extra_mode in cat_modes:
            for extra_t in cat_t_list:
                if extra_mode == mode_used and extra_t == t_used:
                    continue
                # skip settings already in results.csv (no wasted inference)
                cand_sig = (exp_id, cat, seed, ckpt_path.name, int(used_ema),
                            extra_mode, extra_t, cat_reps, blur_sigma, cat_score, "")
                if cand_sig in done:
                    continue
                row_x = _eval_setting(rae, dit, paths, masks, labels, size, blur_sigma,
                                      esize=esize,
                                      mode=extra_mode, t=extra_t, reps=cat_reps,
                                      ode_steps=ode_steps, num_classes=num_classes,
                                      corruption=corruption, seed=seed, shift=shift,
                                      device=device, bs=bs, adaptor=adaptor,
                                      score=cat_score, disc=disc, loco=loco)
                if row_x is None:
                    continue
                row_x, maps_x = row_x
                row_x.update(key_base, mode=extra_mode, t=extra_t, n_images=len(paths))
                sig = _row_sig(row_x)
                if sig not in done:
                    new_rows.append(row_x)
                    done.add(sig)
                    per_image_rows.extend(_per_image_rows(
                        paths, labels, maps_x, exp_id=exp_id, cat=cat, seed=seed,
                        mode=extra_mode, t=extra_t))
                print(f"[eval/{cat}] extra mode={extra_mode} t={extra_t} "
                      f"I-AUROC(max)={row_x['img_auroc_max']:.4f} "
                      f"P-AUROC={row_x['px_auroc']:.4f} AUPRO={row_x['aupro']:.4f}", flush=True)
        del rae, dit, adaptor, disc

    model_cache.clear()
    if new_rows:
        _append_rows(results_csv, new_rows)
    pi_path = out / "per_image.csv"
    _append_rows(pi_path, per_image_rows) if pi_path.exists() else _write_rows(pi_path, per_image_rows)
    write_report(results_csv, out / "report.md", exp_id)
    print(f"wrote {results_csv} ({len(new_rows)} new rows), report -> {out / 'report.md'}")


def unit_tokens(z: torch.Tensor) -> torch.Tensor:
    """(N, C, h, w) latents -> (N*h*w, C) unit tokens, image-major (knn_maps' layout)."""
    return F.normalize(z.flatten(2).transpose(1, 2).reshape(-1, z.shape[1]).float(), dim=1)


@torch.no_grad()
def nearest_token(bank: torch.Tensor, query_z: torch.Tensor, chunk: int = 1024
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
    """k = 1 token kNN of ``latent_draem.knn_maps`` against a pooled bank.

    ``bank`` is ``unit_tokens`` of the bank latents, kept on the compute device in fp32
    (about 0.93 M tokens for MVTec AD: fp16 would halve it but not match knn_maps on
    CPU, and the (chunk x bank) similarity block is what bounds the memory, hence the
    chunk).  Returns ``(maps, img)``: ``maps`` (N, 1, h, w) = 1 - max cos, ``img``
    (N, h, w) = index of the bank image that token matched, so the caller can tell
    which category the nearest neighbour came from.
    """
    n, _c, h, w = query_z.shape
    q = query_z.flatten(2).transpose(1, 2).reshape(-1, query_z.shape[1])
    best, arg = [], []
    for i in range(0, q.shape[0], chunk):
        qc = F.normalize(q[i:i + chunk].to(bank.device).float(), dim=1)
        val, idx = (qc @ bank.T).max(dim=1)
        best.append((1 - val).cpu())
        arg.append((idx // (h * w)).cpu())
    return torch.cat(best).view(n, 1, h, w), torch.cat(arg).view(n, h, w)


def cross_category_fractions(nn_cat: np.ndarray, cat_id: int, labels: np.ndarray
                             ) -> Tuple[float, float]:
    """Fraction of test tokens whose nearest bank token is of another category, on good
    and on anomalous images.  ``nn_cat`` (N, h, w) = category id of each token's match."""
    other = (nn_cat != cat_id).reshape(len(nn_cat), -1).mean(1)
    frac = lambda m: float(other[m].mean()) if m.any() else float("nan")  # noqa: E731
    return frac(labels == 0), frac(labels == 1)


def cmd_knn(args: argparse.Namespace) -> None:
    """Frozen-token kNN control (latent_draem's ``knn``, PatchCore-lite): no training.

    Per category: every ``train/good`` image is encoded by the frozen RAE encoder
    (the same tokens the DiT sees), each test token's map value is ``1 - max cos``
    to that bank, and the 16x16 map goes through the same upsampling, blur and
    metrics as the DiT arms (``latent_cos``), LOCO's per-type metrics included.

    ``--unified``: one bank of all listed categories' train tokens (the multi-class
    counterpart of the joint DiT); each row adds how often a test token's nearest
    neighbour is of another category (``xcat_frac_good`` / ``xcat_frac_bad``).
    """
    from latent_draem import knn_maps
    from iad.train import encode_cache

    device = _device(args.device)
    rae_root = M.setup_rae_root(Path(args.rae_root))
    cfg = load_experiment_config(Path(args.config))
    size = int(cfg.get("size", 256))
    blur_sigma = float(args.blur_sigma)
    unified = bool(args.unified)
    exp_id = "knn_unified" if unified else "knn_frozen"
    out = Path(args.out) / exp_id
    out.mkdir(parents=True, exist_ok=True)
    sections = M.load_official_sections(cfg["rae_config"], rae_root,
                                        cfg.get("rae_config_overrides"))
    rae = M.build_rae(rae_root, M._to_dict(sections[0]), device,
                      require_decoder_ckpt=False)  # the decoder is never used
    M.freeze_encoder(rae)
    results_csv = out / "results.csv"
    done = _read_done(results_csv)
    new_rows: List[Dict[str, Any]] = []

    def encode_category(cat):
        train, _val, test_entries = DSET.split(Path(args.mvtec_root), cat)
        if not train or not test_entries:
            print(f"[knn/{cat}] no train or test images under {args.mvtec_root}", flush=True)
            return None
        paths = [Path(p) for p, _d, _m in test_entries]
        bank = encode_cache(rae, train, size, device)
        train_z = torch.stack([bank[Path(p)] for p in train])
        test_c = encode_cache(rae, paths, size, device)
        return train_z, torch.stack([test_c[p] for p in paths]), test_entries

    def score_category(cat, tok, test_entries, extra=None):
        paths = [p for p, _d, _m in test_entries]
        maps_np = torch.nn.functional.interpolate(
            tok.float(), size=(size, size), mode="bilinear", align_corners=False
        )[:, 0].cpu().numpy()
        masks = np.stack([DSET.load_mask_any(m, size) for _p, _d, m in test_entries])
        labels = np.array([int(d != "good") for _p, d, _m in test_entries])
        loco = _dataset_extras(Path(args.mvtec_root), cat, test_entries, size)
        row = _score_setting(maps_np, masks, labels, size, blur_sigma, loco=loco)
        row.update(exp=exp_id, cat=cat, seed=0, ckpt="none", ema=0, mode="knn", t=0.0,
                   reps=1, score="knn", n_images=len(paths), **(extra or {}))
        if args.save_maps:
            md = Path(args.save_maps) / f"{exp_id}_seed0_knn"
            DSET.save_native_maps(I.blur_maps(maps_np, blur_sigma), test_entries, md, cat)
        if _row_sig(row) not in done:
            new_rows.append(row)
            done.add(_row_sig(row))
        print(f"[knn/{cat}] I-AUROC(max)={row['img_auroc_max']:.4f} "
              f"P-AUROC={row['px_auroc']:.4f} AUPRO={row['aupro']:.4f}"
              + (f" xcat good/bad={extra['xcat_frac_good']:.3f}/{extra['xcat_frac_bad']:.3f}"
                 if extra else "")
              + (f" logical={row.get('img_auroc_max_logical', float('nan')):.4f} "
                 f"structural={row.get('img_auroc_max_structural', float('nan')):.4f}"
                 if loco and "types" in loco else ""), flush=True)

    cats = _parse_categories(args.categories)
    if not unified:
        for cat in cats:
            enc = encode_category(cat)
            if enc is None:
                continue
            train_z, test_z, test_entries = enc
            tok = knn_maps(train_z.to(device), test_z.to(device), k=1)  # (N, 1, h, w)
            score_category(cat, tok, test_entries)
    else:
        encoded = {c: e for c in cats if (e := encode_category(c)) is not None}
        # every category's test images are scored against the pooled bank; the bank
        # image -> category map tells which category each token's neighbour came from
        bank_cat = torch.cat([torch.full((len(e[0]),), i) for i, e in enumerate(encoded.values())])
        bank = unit_tokens(torch.cat([e[0] for e in encoded.values()])).to(device)
        print(f"[knn/unified] bank {len(bank_cat)} images, {len(bank)} tokens, "
              f"{len(encoded)} categories", flush=True)
        for i, (cat, (_train_z, test_z, test_entries)) in enumerate(encoded.items()):
            tok, nn_img = nearest_token(bank, test_z, chunk=1024)
            labels = np.array([int(d != "good") for _p, d, _m in test_entries])
            good, bad = cross_category_fractions(bank_cat[nn_img].numpy(), i, labels)
            score_category(cat, tok, test_entries,
                           extra=dict(xcat_frac_good=good, xcat_frac_bad=bad))
    if new_rows:
        _append_rows(results_csv, new_rows)
    write_report(results_csv, out / "report.md", exp_id)
    print(f"wrote {results_csv} ({len(new_rows)} new rows)")


LEGACY_SCORES = ("pixel", "latent_cos", "latent_l2", "disc")


def _build_reference_dit(cfg: Dict[str, Any], rae_root: Path, device: torch.device):
    """The released ImageNet DiT of a checkpoint's ``rae_config`` (same latent grid):
    the generic image prior that ``fm_ratio`` compares the fine-tuned DiT with."""
    sections = M.load_official_sections(cfg["rae_config"], rae_root,
                                        cfg.get("rae_config_overrides"))
    ref = M.build_dit(M._to_dict(sections[1]), rae_root, device, require_ckpt=True,
                      grid=cfg.get("latent_grid"))
    ref.requires_grad_(False)
    return ref.eval()


def _eval_flow(rae, dit, adaptor, cfg, args, scores, *, cat, ckpt_path, used_ema, exp_id,
               seed, modes, t_values, reps, ode_steps, num_classes, shift, device,
               blur_sigma, done, out_dir, corruption="flow", drop_unit=None):
    """Generative evaluation of a flow-path checkpoint (arm A): for every
    ``(mode, t)`` setting, all of ``scores`` (``I.FLOW_SCORES``) from the same noise
    draws and DiT passes (``I.reconstruct_scores``); one row per score and blur
    sigma, and per mode one grid of restorations (middle noise level) under
    ``out_dir/viz``.  Returns ``(new result rows, per-image rows)``."""
    size = int(cfg.get("size", 256))
    esize = int(cfg.get("eval_size", size))
    blurs = ([float(b) for b in str(args.blur_sweep).split(",") if b.strip()]
             if args.blur_sweep else [float(blur_sigma)])
    settings = [(m, float(t), max(int(reps), 1) if m == "multi" else 1)
                for m in modes for t in t_values]
    # `clean` has no mask: its rows carry no drop_unit, so a token pass does not redo them
    du = lambda m: "" if (m == "clean" or not drop_unit) else drop_unit  # noqa: E731
    key = lambda m, t, r, sc, b: (exp_id, cat, seed, ckpt_path.name, int(used_ema),  # noqa: E731
                                  m, float(t), int(r), float(b), sc, du(m))
    if all(key(m, t, r, sc, b) in done
           for m, t, r in settings for sc in scores for b in blurs):
        return [], []
    paths, masks, labels, loco, _entries = _test_set(Path(args.mvtec_root), cat, esize)
    if not paths:
        return [], []
    bs = int(args.batch_size)
    rows, pi_rows = [], []
    # one grid of restorations per mode, at the middle noise level (first score's map)
    t_viz = sorted(float(t) for t in t_values)[len(t_values) // 2]
    to_u8 = lambda a: (a.cpu().permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)  # noqa: E731
    for mode, t, r_eff in settings:
        todo = [sc for sc in scores if any(key(mode, t, r_eff, sc, b) not in done for b in blurs)]
        if not todo:
            continue
        viz = int(args.viz) > 0 and esize == size and t == t_viz
        acc: Dict[str, List[np.ndarray]] = {sc: [] for sc in todo}
        ins: List[np.ndarray] = []
        recs: List[np.ndarray] = []
        passes = 0
        t0 = time.time()
        for start in range(0, len(paths), bs):
            chunk = paths[start:start + bs]
            x = torch.stack([load_rgb(p, size) for p in chunk]).to(device)
            xh, maps, meta = I.reconstruct_scores(
                rae, dit, x, list(range(start, start + len(chunk))), todo, mode=mode, t=t,
                repeats=r_eff, ode_steps=ode_steps, num_classes=num_classes,
                corruption=corruption, seed=seed, time_dist_shift=shift, adaptor=adaptor,
                drop_unit=drop_unit or str(cfg.get("noise", {}).get("drop_unit", "element")))
            passes = meta["dit_passes"]
            for sc in todo:
                acc[sc].append(maps[sc].cpu().numpy())
            if viz:
                ins.append(to_u8(x))
                recs.append(to_u8(xh))
        sec = (time.time() - t0) / max(len(paths), 1)
        if viz:
            I.save_viz(np.concatenate(ins), np.concatenate(recs),
                       _resize_maps(np.concatenate(acc[todo[0]], axis=0), esize), masks, labels,
                       Path(out_dir) / "viz" / (f"{cat}_{exp_id}_{mode}_t{t:g}_{todo[0]}"
                                                + (f"_{du(mode)}" if du(mode) else "") + ".png"),
                       n_normal=max(1, int(args.viz) // 3))
        for sc in todo:
            maps_np = _resize_maps(np.concatenate(acc[sc], axis=0), esize)
            for b in blurs:
                if key(mode, t, r_eff, sc, b) in done:
                    continue
                row = _score_setting(maps_np, masks, labels, esize, b, loco=loco)
                row.update(exp=exp_id, cat=cat, seed=seed, reps=r_eff, score=sc,
                           ckpt=ckpt_path.name, ema=int(used_ema), mode=mode, t=t,
                           n_images=len(paths), infer_s_per_img=round(sec, 4),
                           dit_passes_per_img=passes, drop_unit=du(mode))
                rows.append(row)
                done.add(key(mode, t, r_eff, sc, b))
                print(f"[eval/{cat}] {mode:<6} t={t:<4g} reps={r_eff} {sc:<10} blur={b:<4g} "
                      f"I-AUROC(max)={row['img_auroc_max']:.4f} P-AUROC={row['px_auroc']:.4f} "
                      f"AUPRO={row['aupro']:.4f} ({sec:.3f}s/img)", flush=True)
            for r in _per_image_rows(paths, labels, maps_np, exp_id=exp_id, cat=cat, seed=seed,
                                     mode=mode, t=t):
                r["score"] = sc
                pi_rows.append(r)
    return rows, pi_rows


def _eval_fm(rae, dit, ref_dit, adaptor, cfg, args, *, cat, ckpt_path, used_ema, exp_id,
             seed, t_values, reps, num_classes, device, blur_sigma, done):
    """Density scores of a flow-path checkpoint (``I.fm_error_maps``): per noise level
    ``fm_err`` (fine-tuned DiT) and ``fm_ratio`` (minus the released DiT), plus the
    aggregates over the t grid ``fm_{err,ratio,ref}_{lw,avg}`` (rows with ``t = -1``).
    Returns ``(new result rows, per-image rows)``."""
    size = int(cfg.get("size", 256))
    esize = int(cfg.get("eval_size", size))
    blurs = ([float(b) for b in str(args.blur_sweep).split(",") if b.strip()]
             if args.blur_sweep else [float(blur_sigma)])
    ts = [float(t) for t in t_values]
    reps = max(int(reps), 1)
    names = ([(f"fm_{q}", t) for t in ts for q in ("err", "ratio")]
             + [(f"fm_{q}_{a}", -1.0) for q in ("err", "ratio", "ref") for a in I.FM_AGGS])
    key = lambda nm, t, b: (exp_id, cat, seed, ckpt_path.name, int(used_ema), "fm",  # noqa: E731
                            float(t), reps, float(b), nm, "")
    if all(key(nm, t, b) in done for nm, t in names for b in blurs):
        return [], []
    paths, masks, labels, loco, _entries = _test_set(Path(args.mvtec_root), cat, esize)
    if not paths:
        return [], []
    bs = int(args.batch_size)
    err: Dict[float, List[np.ndarray]] = {t: [] for t in ts}
    ref: Dict[float, List[np.ndarray]] = {t: [] for t in ts}
    t0 = time.time()
    for start in range(0, len(paths), bs):
        chunk = paths[start:start + bs]
        x = torch.stack([load_rgb(p, size) for p in chunk]).to(device)
        out = I.fm_error_maps(rae, dit, ref_dit, x, list(range(start, start + len(chunk))),
                              t_values=ts, repeats=reps, num_classes=num_classes, seed=seed,
                              adaptor=adaptor)
        for t, (e, r) in out.items():
            err[t].append(e.cpu().numpy())
            ref[t].append(r.cpu().numpy())
    sec = (time.time() - t0) / max(len(paths), 1)
    e_t = {t: _resize_maps(np.concatenate(err[t], axis=0), esize) for t in ts}
    r_t = {t: _resize_maps(np.concatenate(ref[t], axis=0), esize) for t in ts}
    maps: Dict[Tuple[str, float], np.ndarray] = {}
    for t in ts:
        maps[("fm_err", t)] = e_t[t]
        maps[("fm_ratio", t)] = e_t[t] - r_t[t]
    for a in I.FM_AGGS:
        maps[(f"fm_err_{a}", -1.0)] = I.fm_aggregate(e_t, a)
        maps[(f"fm_ref_{a}", -1.0)] = I.fm_aggregate(r_t, a)
        maps[(f"fm_ratio_{a}", -1.0)] = maps[(f"fm_err_{a}", -1.0)] - maps[(f"fm_ref_{a}", -1.0)]
    rows, pi_rows = [], []
    for nm, t in names:
        maps_np = maps[(nm, t)]
        for b in blurs:
            if key(nm, t, b) in done:
                continue
            row = _score_setting(maps_np, masks, labels, esize, b, loco=loco,
                                 quantile_pro=True)  # squared errors are heavy-tailed
            row.update(exp=exp_id, cat=cat, seed=seed, reps=reps, score=nm,
                       ckpt=ckpt_path.name, ema=int(used_ema), mode="fm", t=float(t),
                       n_images=len(paths), infer_s_per_img=round(sec, 4),
                       dit_passes_per_img=2 * reps * (len(ts) if t < 0 else 1))
            rows.append(row)
            done.add(key(nm, t, b))
            print(f"[eval/{cat}] {nm:<13} t={'all' if t < 0 else f'{t:g}':<4} blur={b:<4g} "
                  f"I-AUROC(max)={row['img_auroc_max']:.4f} "
                  f"I-AUROC(mean)={row['img_auroc_mean']:.4f} "
                  f"P-AUROC={row['px_auroc']:.4f} AUPRO={row['aupro']:.4f}", flush=True)
        for r in _per_image_rows(paths, labels, maps_np, exp_id=exp_id, cat=cat, seed=seed,
                                 mode="fm", t=float(t)):
            r["score"] = nm
            pi_rows.append(r)
    return rows, pi_rows


def _test_set(root: Path, cat: str, esize: int):
    """``(paths, masks@esize, labels, loco, entries)`` of a category's test split."""
    _train, _val, entries = DSET.split(root, cat)
    del _train, _val  # test split only; training data never touched here
    # test entries are (path, defect_name, masks) — project convention
    paths = [Path(p) for p, _defect, _m in entries]
    masks = (np.stack([DSET.load_mask_any(m, esize) for _p, _d, m in entries])
             if entries else np.zeros((0, esize, esize), bool))
    labels = np.array([int(d != "good") for _p, d, _m in entries])
    return paths, masks, labels, _dataset_extras(root, cat, entries, esize), entries


def _dataset_extras(root: Path, cat: str, entries, esize: int) -> Optional[Dict[str, Any]]:
    """Dataset-specific metric inputs for ``_score_setting``: MVTec LOCO -> per-type
    metrics + sPRO on the per-defect masks; MVTec AD 2 -> AUPRO@0.05 + pixel F1-max."""
    if DSET.is_ad2(root, cat):
        return dict(ad2=True)
    if DSET.is_loco(root, cat):
        return dict(types=np.array([d for _p, d, _m in entries]),
                    defects=DSET.loco_defects([m for _p, _d, m in entries], esize,
                                              DSET.loco_defects_config(root, cat)))
    return None


def _resize_maps(maps_np: np.ndarray, esize: int) -> np.ndarray:
    """Bilinearly resize ``(N, H, W)`` raw maps to the metric resolution."""
    if maps_np.shape[-1] == esize and maps_np.shape[-2] == esize:
        return maps_np
    t = torch.from_numpy(np.ascontiguousarray(maps_np, dtype=np.float32)).unsqueeze(1)
    return F.interpolate(t, size=(esize, esize), mode="bilinear",
                         align_corners=False)[:, 0].numpy()


def _eval_multi(rae, dit, adaptor, disc, cfg, args, spec_strs, *, cat, ckpt_path, used_ema,
                exp_id, seed, t, num_classes, device, blur_sigma, done):
    """Localization ablation: every score spec (``I.parse_score_spec``) and blur
    sigma of one SimpleNet-path checkpoint from shared DiT passes.  Returns
    ``(new result rows, per-image rows)``."""
    size = int(cfg.get("size", 256))
    esize = int(cfg.get("eval_size", size))
    blurs = ([float(b) for b in str(args.blur_sweep).split(",") if b.strip()]
             if args.blur_sweep else [float(blur_sigma)])
    specs = [I.parse_score_spec(sp) for sp in spec_strs]
    keep = []
    for sp in specs:
        if ({"disc", "pxhead"} & set(sp["needs"])) and disc is None:
            print(f"[eval/{cat}] {sp['spec']} skipped: {ckpt_path.name} has no discriminator",
                  flush=True)
        elif "pxhead" in sp["needs"] and getattr(disc, "pix", None) is None:
            print(f"[eval/{cat}] {sp['spec']} skipped: {ckpt_path.name} has no pixel head",
                  flush=True)
        elif "draem" in sp["needs"] and not DS.is_unet(disc):
            print(f"[eval/{cat}] {sp['spec']} skipped: {ckpt_path.name} has no DRAEM U-Net",
                  flush=True)
        elif ({"disc", "pxhead"} & set(sp["needs"])) and DS.is_unet(disc):
            print(f"[eval/{cat}] {sp['spec']} skipped: {ckpt_path.name} has the DRAEM U-Net, "
                  "not a token head", flush=True)
        else:
            keep.append(sp)
    specs = keep
    key = lambda sp, b: (exp_id, cat, seed, ckpt_path.name, int(used_ema), "single",  # noqa: E731
                         float(t), 1, float(b), sp["spec"], "")
    specs = [sp for sp in specs if any(key(sp, b) not in done for b in blurs)]
    if not specs:
        return [], []
    paths, masks, labels, loco, entries = _test_set(Path(args.mvtec_root), cat, esize)
    if not paths:
        return [], []
    bs = int(args.batch_size)
    raw: Dict[str, List[np.ndarray]] = {sp["spec"]: [] for sp in specs}
    oracle = [sp for sp in specs if sp["base"] in I.ORACLE_BASES]
    passes = [sp for sp in specs if sp["base"] not in I.ORACLE_BASES]
    kmax = max([sp["shifts"] for sp in passes], default=0)
    t0 = time.time()
    for start in range(0, len(paths), bs):
        chunk = paths[start:start + bs]
        x = torch.stack([load_rgb(p, size) for p in chunk]).to(device)
        _xh, maps = I.score_maps(rae, dit, x, passes, t=t, num_classes=num_classes,
                                 adaptor=adaptor, disc=disc)
        for name, m in maps.items():
            raw[name].append(m.cpu().numpy())
        for sp in oracle:  # GT through a GxG token grid (the masks, not the model)
            g = int(sp["base"][len("oracle"):])
            mk = masks[start:start + len(chunk)]
            mk = (_resize_maps(mk.astype(np.float32), size) > 0.5) if esize != size else mk
            m = torch.from_numpy(I.mask_oracle(mk, g)).to(device)
            if sp["gf"]:
                m = I.guided_filter(m, x, r=max(1, int(round(size / g))))
            raw[sp["spec"]].append(m.cpu().numpy())
    sec = (time.time() - t0) / max(len(paths), 1)
    rows, pi_rows = [], []
    for sp in specs:
        maps_np = _resize_maps(np.concatenate(raw[sp["spec"]], axis=0), esize)
        for b in blurs:
            if key(sp, b) in done:
                continue
            row = _score_setting(maps_np, masks, labels, esize, b, loco=loco)
            row.update(exp=exp_id, cat=cat, seed=seed, reps=1, score=sp["spec"],
                       ckpt=ckpt_path.name, ema=int(used_ema), mode="single", t=float(t),
                       n_images=len(paths), infer_s_per_img=round(sec, 4),
                       dit_passes_per_img=sp["shifts"] if sp["base"] not in I.ORACLE_BASES
                       else 0)
            rows.append(row)
            done.add(key(sp, b))
            print(f"[eval/{cat}] {sp['spec']:<22} blur={b:<4g} "
                  f"I-AUROC(max)={row['img_auroc_max']:.4f} P-AUROC={row['px_auroc']:.4f} "
                  f"AUPRO={row['aupro']:.4f}" + (f" sPRO={row['spro']:.4f}" if loco and "spro" in row else "")
                  + (f" AUPRO@0.05={row['aupro_005']:.4f} F1max={row.get('px_f1max', float('nan')):.4f}" if "aupro_005" in row else ""),
                  flush=True)
            if args.save_maps and b == float(blur_sigma):
                md = Path(args.save_maps) / f"{exp_id}_seed{seed}_{sp['spec']}"
                DSET.save_native_maps(I.blur_maps(maps_np, b), entries, md, cat)
        for r in _per_image_rows(paths, labels, maps_np, exp_id=exp_id, cat=cat, seed=seed,
                                 mode="single", t=float(t)):
            r["score"] = sp["spec"]
            pi_rows.append(r)
    return rows, pi_rows


def _per_image_rows(paths, labels, maps_np, *, exp_id, cat, seed, mode, t) -> List[Dict[str, Any]]:
    return [{
        "exp": exp_id, "cat": cat, "seed": seed, "mode": mode, "t": t,
        "image": p.name, "label": int(labels[i]),
        **{f"score_{a}": float(I.image_score(maps_np[i:i + 1], a)[0])
           for a in IMAGE_AGGS},
    } for i, p in enumerate(paths)]


def _eval_setting(rae, dit, paths, masks, labels, size, blur_sigma, *, mode, t, reps,
                  ode_steps, num_classes, corruption, seed, shift, device, bs,
                  adaptor=None, score="pixel", disc=None, loco=None, esize=None):
    """Run one (mode, t) setting. Returns ``(row, maps_np)`` or ``None``."""
    esize = int(esize or size)
    maps_list = []
    infer_time = 0.0
    dit_passes = 0
    for start in range(0, len(paths), bs):
        chunk = paths[start:start + bs]
        x = torch.stack([load_rgb(p, size) for p in chunk]).to(device)
        idxs = list(range(start, start + len(chunk)))
        t0 = time.time()
        _, maps, meta = I.reconstruct(
            rae, dit, x, idxs, mode=mode, t=t, repeats=reps, ode_steps=ode_steps,
            num_classes=num_classes, corruption=corruption, seed=seed,
            time_dist_shift=shift, adaptor=adaptor, score=score, disc=disc)
        infer_time += time.time() - t0
        dit_passes = meta["dit_passes"]
        maps_list.append(maps.cpu().numpy())
    if not maps_list:
        return None
    maps_np = _resize_maps(np.concatenate(maps_list, axis=0), esize)
    row = _score_setting(maps_np, masks, labels, esize, blur_sigma, loco=loco)
    row.update(infer_s_per_img=round(infer_time / max(len(paths), 1), 4),
               dit_passes_per_img=dit_passes)
    return row, maps_np


def _quantile_maps(maps: np.ndarray, n_sample: int = 2_000_000) -> np.ndarray:
    """Maps -> their pixel-quantile in [0, 1] (monotone, so every ranking is kept).

    ``aupro`` places its 200 thresholds evenly between a map's min and max.  For
    heavy-tailed scores (squared errors: a few defect pixels far above everything)
    almost all of them land where the false-positive rate is ~0 and the PRO curve up
    to FPR 0.3 is interpolated from two or three points.  In quantile units the
    thresholds are evenly spaced in pixel fraction instead."""
    flat = maps.ravel()
    if flat.size > n_sample:
        flat = np.random.default_rng(0).choice(flat, n_sample, replace=False)
    ref = np.sort(flat)
    return (np.searchsorted(ref, maps, side="right") / float(ref.size)).astype(np.float32)


def _score_setting(maps_np: np.ndarray, masks: np.ndarray, labels: np.ndarray,
                   size: int, blur_sigma: float,
                   loco: Optional[Dict[str, Any]] = None,
                   quantile_pro: bool = False) -> Dict[str, Any]:
    """Metrics of one setting. ``loco`` (``_dataset_extras``; MVTec LOCO: ``types``, ``defects``) adds
    image AUROC per anomaly type (each type vs the good images) and sPRO@0.05.
    ``quantile_pro``: AUPRO on quantile-transformed maps (``_quantile_maps``; heavy-tailed
    scores), the usual estimate kept as ``aupro_lin``; every other metric is unchanged."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    if not np.isfinite(maps_np).all():
        raise RuntimeError("anomaly maps contain NaN/inf: the checkpoint's weights are "
                           "non-finite (check the training log for NON-FINITE gradients)")
    blurred = I.blur_maps(maps_np, float(blur_sigma))
    px = evaluate_maps(blurred, masks, labels, do_pro=True)
    row: Dict[str, Any] = {
        "px_auroc": px["px_auroc"], "px_ap": px["px_ap"], "aupro": px["aupro"],
        "blur_sigma": float(blur_sigma),
    }
    pro_maps = blurred
    if quantile_pro:
        pro_maps = _quantile_maps(blurred)
        row["aupro_lin"] = row["aupro"]
        row["aupro"] = float(aupro(masks, pro_maps))
    two = labels.min() != labels.max()
    for agg in IMAGE_AGGS:
        scores = I.image_score(blurred, agg)
        row[f"img_auroc_{agg}"] = float(roc_auc_score(labels, scores)) if two else float("nan")
        row[f"img_ap_{agg}"] = float(average_precision_score(labels, scores)) if two else float("nan")
    if loco is not None and loco.get("ad2"):
        # MVTec AD 2 reports AU-PRO up to FPR 0.05; F1-max is the threshold-free
        # stand-in for its SegF1 (whose threshold comes from the evaluation server)
        from sklearn.metrics import precision_recall_curve
        row["aupro_005"] = float(aupro(masks, pro_maps, max_fpr=0.05))
        if masks.any():
            pr, rc, _ = precision_recall_curve(masks.ravel(), blurred.ravel())
            row["px_f1max"] = float(np.max(2 * pr * rc / np.maximum(pr + rc, 1e-12)))
    if loco is not None and "types" in loco:
        types, defects = loco["types"], loco["defects"]
        row["spro"] = DSET.spro(blurred, labels, defects)
        for full, short in DSET.LOCO_SHORT.items():
            sel = (labels == 0) | (types == full)
            if not (types == full).any():
                continue
            for agg in IMAGE_AGGS:
                sc = I.image_score(blurred[sel], agg)
                row[f"img_auroc_{agg}_{short}"] = float(roc_auc_score(labels[sel], sc))
            row[f"spro_{short}"] = DSET.spro(
                blurred, labels, [d for d in defects if types[d[0]] == full])
    return row


# ---------------------------------------------------------------------------
# results table / report
# ---------------------------------------------------------------------------

RESULT_FIELDS = [
    "exp", "cat", "seed", "ckpt", "ema", "mode", "t", "reps", "score",
    "blur_sigma", "n_images", "img_auroc_mean", "img_auroc_max", "img_auroc_top1",
    "img_ap_mean", "img_ap_max", "img_ap_top1", "px_auroc", "px_ap", "aupro", "aupro_lin",
    "img_auroc_max_logical", "img_auroc_max_structural", "spro", "spro_logical",
    "spro_structural", "aupro_005", "px_f1max", "xcat_frac_good", "xcat_frac_bad",
    "infer_s_per_img", "dit_passes_per_img", "drop_unit",
]


def _row_sig(row: Dict[str, Any]) -> tuple:
    return (row.get("exp"), row.get("cat"), row.get("seed"), row.get("ckpt"),
            row.get("ema"), row.get("mode"), row.get("t"), row.get("reps"),
            row.get("blur_sigma"), row.get("score") or "pixel",
            row.get("drop_unit") or "")  # dropout arm's mask unit; empty for every other arm


def _read_done(csv_path: Path) -> set:
    if not csv_path.exists():
        return set()
    done = set()
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            done.add((r.get("exp"), r.get("cat"), int(r.get("seed", 0)), r.get("ckpt"),
                      int(r.get("ema", 0)), r.get("mode"), float(r.get("t", 0)),
                      int(r.get("reps", 1)), float(r.get("blur_sigma", 0)),
                      r.get("score") or "pixel",  # rows from before 'score' = pixel
                      r.get("drop_unit") or ""))
    return done


def _write_rows(csv_path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fields = _union_fields(rows)
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _append_rows(csv_path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fields = _union_fields(rows)
    if csv_path.exists():
        with csv_path.open() as f:
            existing = next(csv.reader(f), None)
        if existing:
            fields = list(dict.fromkeys(existing + fields))
            if len(fields) > len(existing):
                # new columns (e.g. aupro_lin of the density scores): rewrite under the
                # wider header, or the new values would sit past the header's last column
                with csv_path.open() as f:
                    old = list(csv.DictReader(f))
                tmp = csv_path.with_suffix(csv_path.suffix + ".tmp")
                with tmp.open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                    w.writeheader()
                    for r in old:
                        w.writerow({k: v for k, v in r.items() if k is not None})
                tmp.replace(csv_path)
    with csv_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if csv_path.stat().st_size == 0:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def _union_fields(rows: List[Dict[str, Any]]) -> List[str]:
    seen: Dict[str, None] = {}
    for r in rows:
        for k in r:
            seen.setdefault(k)
    order = [k for k in RESULT_FIELDS if k in seen]
    order += [k for k in seen if k not in order]
    return order


def write_report(csv_path: Path, report_path: Path, exp_id: str) -> None:
    """Aggregate + per-category markdown tables from results.csv."""
    if not csv_path.exists():
        return
    with csv_path.open() as f:
        rows = [r for r in csv.DictReader(f) if r.get("exp") == exp_id or not exp_id]
    if not rows:
        return

    metrics = ["img_auroc_mean", "img_auroc_max", "img_auroc_top1",
               "img_ap_mean", "img_ap_max", "img_ap_top1",
               "px_auroc", "px_ap", "aupro"]
    loco_metrics = ["img_auroc_max_logical", "img_auroc_max_structural",
                    "img_auroc_mean_logical", "img_auroc_mean_structural",
                    "spro", "spro_logical", "spro_structural", "aupro_005", "px_f1max"]
    metrics += [m for m in loco_metrics if any(r.get(m) not in (None, "") for r in rows)]
    def ckpt_kind(name: Optional[str]) -> str:
        # per-category runs have one checkpoint per category (carpet_best.pt,
        # grid_best.pt, ...): aggregate over categories by best/last, not by file
        name = str(name or "")
        return name.rsplit("_", 1)[-1].replace(".pt", "") if "_" in name else name

    groups: Dict[tuple, List[Dict[str, str]]] = {}
    for r in rows:
        groups.setdefault((r.get("mode"), r.get("t"), r.get("reps"), ckpt_kind(r.get("ckpt")),
                           r.get("score") or "pixel"), []).append(r)

    def mean(vals: List[float]) -> float:
        vals = [v for v in vals if not math.isnan(v)]
        return float(np.mean(vals)) if vals else float("nan")

    def fmt(r: Dict[str, Any], m: str) -> str:
        v = r.get(m)
        if v in (None, ""):
            return "n/a"
        try:
            return f"{float(v):.4f}"
        except ValueError:
            return str(v)

    config_cols = ["mode", "t", "reps", "ckpt", "score"]

    def table_header(cols: List[str]) -> List[str]:
        hdr = "| " + " | ".join(cols + metrics) + " |"
        return [hdr, "|" + "---|" * (len(cols) + len(metrics))]

    lines = [f"# RAE-DiT IAD results ({exp_id})", "",
             "Aggregate = mean over categories (ckpt = best / last). Image AUROC/AP reported",
             "for all three aggregations (mean / max / top-1% pixel scores).", "", "## Aggregate", ""]
    lines += table_header(config_cols)
    for key, rs in sorted(groups.items()):
        mode, t, reps, ckpt, sc = key
        cells = []
        for m in metrics:
            vals = [float(r[m]) for r in rs if r.get(m) not in (None, "")]
            cells.append(f"{mean(vals):.4f}" if vals else "n/a")
        lines.append(f"| {mode} | {t} | {reps} | {ckpt} | {sc} | " + " | ".join(cells) + " |")

    lines += ["", "## Per-category", ""]
    lines += table_header(["cat"] + config_cols)
    for r in sorted(rows, key=lambda r: (r.get("ckpt", ""), r.get("mode", ""),
                                         float(r.get("t", 0)), r.get("cat", ""))):
        head = [str(r.get("cat")), str(r.get("mode")), str(r.get("t")),
                str(r.get("reps")), str(r.get("ckpt")), str(r.get("score") or "pixel")]
        lines.append("| " + " | ".join(head + [fmt(r, m) for m in metrics]) + " |")
    report_path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="train the DiT on MVTec normal images")
    tr.add_argument("--config", required=True, help="experiment YAML (configs/*.yaml)")
    tr.add_argument("--rae-root", default=str(HERE.parent / "rae_fidelity" / "RAE"))
    tr.add_argument("--mvtec-root",
                    default="/home/maometus/Documents/datasets/mvtec_anomaly_detection")
    tr.add_argument("--out", default=str(HERE / "results_dit_iad"))
    tr.add_argument("--categories", nargs="+", default=["pilot"],
                    help="'all' | 'pilot' | 'loco' | category names (space or comma separated)")
    tr.add_argument("--scope", choices=["joint", "per_category"], default=None)
    tr.add_argument("--ckpt-dir", default=None,
                    help="root for checkpoints (<ckpt-dir>/<exp_id>/); default: --out")
    tr.add_argument("--keep-results", action="store_true",
                    help="do not archive this experiment's earlier results (a later "
                         "category of a run trained one category at a time)")
    tr.add_argument("--seed", type=int, default=None)
    tr.add_argument("--steps", type=int, default=None)
    tr.add_argument("--batch-size", type=int, default=None,
                    help="micro-batch size (gradient accumulation keeps the effective batch)")
    tr.add_argument("--grad-accum", type=int, default=None,
                    help="gradient accumulation steps (effective batch = batch-size * grad-accum)")
    tr.add_argument("--lambda-fm", type=float, default=None,
                    help="override experiment.lambda_fm (hybrid ablations)")
    tr.add_argument("--noise-sigma", type=float, nargs="+", default=None, metavar="SIGMA",
                    help="override noise.sigma (SimpleNet-style corruption: every arm but A); "
                         "one value, or LO HI for sigma ~ U(LO, HI) per sample")
    tr.add_argument("--sdpa", choices=["auto", "math"], default=None,
                    help="attention kernels: auto (fused, default) or math (debug NaNs)")
    tr.add_argument("--lambda-latent", type=float, default=None,
                    help="override experiment.lambda_latent (latent restore term)")
    tr.add_argument("--resume", default=None, help="checkpoint to resume from")
    tr.add_argument("--no-ema", action="store_true")
    tr.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="recompute DiT block activations in backward: slower step, "
                         "much less GPU memory (default: use the config)")
    tr.add_argument("--ema-device", choices=["cuda", "cpu"], default=None,
                    help="where EMA weights live: cuda = fastest, cpu = frees "
                         "~4 bytes/param of GPU memory (default: use the config)")
    tr.add_argument("--adaptor", choices=list(A.ADAPTOR_TYPES), default=None,
                    help="feature adaptor between the frozen encoder and the "
                         "DiT/decoder (experiments F/G; default: use the config)")
    tr.add_argument("--adaptor-rank", type=int, default=None,
                    help="adaptor bottleneck: hidden = latent_dim // rank")
    tr.add_argument("--device", default=None)

    ev = sub.add_parser("eval", help="evaluate anomaly detection metrics")
    ev.add_argument("--config", default=None,
                    help="optional; ckpt's embedded config is used when omitted")
    ev.add_argument("--exp-id", default=None, help="label when --config is omitted")
    ev.add_argument("--ckpt", default=None,
                    help="checkpoint path (default: auto-resolve <cat>_best/joint_best in --out)")
    ev.add_argument("--ckpt-which", choices=["best", "last"], default="best")
    ev.add_argument("--ckpt-dir", default=None,
                    help="root the checkpoints were trained into (<ckpt-dir>/<exp_id>/); "
                         "default: --out")
    ev.add_argument("--rae-root", default=str(HERE.parent / "rae_fidelity" / "RAE"))
    ev.add_argument("--mvtec-root",
                    default="/home/maometus/Documents/datasets/mvtec_anomaly_detection")
    ev.add_argument("--out", default=str(HERE / "results_dit_iad"))
    ev.add_argument("--categories", nargs="+", default=["all"],
                    help="'all' | 'pilot' | 'loco' | category names (space or comma separated)")
    ev.add_argument("--seed", type=int, default=None)
    ev.add_argument("--mode", default=None,
                    help="single | multi | ode | clean (comma list for sweeps); clean = "
                         "no mask, dropout checkpoints only")
    ev.add_argument("--t", default=None, help="noise level(s), comma list")
    ev.add_argument("--repeats", type=int, default=None, help="repetitions for mode=multi")
    ev.add_argument("--ode-steps", type=int, default=None)
    ev.add_argument("--blur-sigma", type=float, default=None)
    ev.add_argument("--score", default=None,
                    help="anomaly map: pixel = |x - D(z^)| after the decoder; latent_cos / "
                         "latent_l2 = token distance between E(x) and the DiT output z^, "
                         "no decoder (experiment J; works on any checkpoint); disc = "
                         "DRAEM's learned segmentation map (SimpleNet arms). A comma list "
                         "and the localization variants (base[+sK][+gf], bases dec_diff, "
                         "pxhead, fuse_dec, fuse_pixel, fuse_disc, oracle16, oracle32; "
                         "see iad/infer.py) are computed together from shared DiT passes "
                         "(SimpleNet arms). Flow-path checkpoints (arm A): a comma list of "
                         "latent_cos, latent_l2, pixel, dec_diff (= |D(z) - D(z^)|) is "
                         "computed for every --mode x --t setting from shared passes, and "
                         "fm adds the density scores (fm_err / fm_ratio per --fm-t level "
                         "plus their aggregates; --repeats noise draws)")
    ev.add_argument("--fm-t", default=None, metavar="T1,T2,..",
                    help="noise levels of the density scores (score fm); default: --t")
    ev.add_argument("--drop-unit", choices=["element", "token"], default=None,
                    help="mask unit of the test-time dropout (dropout checkpoints only; "
                         "default: the checkpoint's noise.drop_unit). When given it is "
                         "recorded in the drop_unit column of the result rows")
    ev.add_argument("--blur-sweep", default=None, metavar="S1,S2,..",
                    help="score every map at each of these blur sigmas (one row each)")
    ev.add_argument("--save-maps", default=None, metavar="DIR",
                    help="also write the blurred anomaly maps as float TIFFs at native "
                         "resolution (<DIR>/<exp>_seed<S>_<score>/<cat>/test/<type>/), "
                         "the layout MVTec's LOCO evaluation script reads")
    ev.add_argument("--batch-size", type=int, default=16)
    ev.add_argument("--viz", type=int, default=6, help="grid images per category (0=off)")
    ev.add_argument("--device", default=None)
    kn = sub.add_parser("knn", help="frozen-token kNN control (no training)")
    kn.add_argument("--config", required=True,
                    help="any experiment YAML: only its rae_config and size are used")
    kn.add_argument("--rae-root", default=str(HERE.parent / "rae_fidelity" / "RAE"))
    kn.add_argument("--mvtec-root",
                    default="/home/maometus/Documents/datasets/mvtec_anomaly_detection")
    kn.add_argument("--out", default=str(HERE / "results_dit_iad"),
                    help="results go to <out>/knn_frozen/ (<out>/knn_unified/ with --unified)")
    kn.add_argument("--unified", action="store_true",
                    help="one bank of all --categories' train tokens instead of one per "
                         "category (multi-class setting)")
    kn.add_argument("--categories", nargs="+", default=["all"])
    kn.add_argument("--blur-sigma", type=float, default=4.0)
    kn.add_argument("--save-maps", default=None, metavar="DIR")
    kn.add_argument("--device", default=None)
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "knn":
        cmd_knn(args)
    else:
        cmd_eval(args)


if __name__ == "__main__":
    main()
