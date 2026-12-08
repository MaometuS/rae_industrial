# RAE-DiT IAD results (J_latent_simplenet_nodecoder)

Aggregate = mean over categories. Image AUROC/AP reported for all three
aggregations (mean / max / top-1% pixel scores).

## Aggregate

| mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single | 0.1 | 1 | joint_best.pt | pixel | 0.4081 | 0.5706 | 0.5438 | 0.6356 | 0.7290 | 0.7219 | 0.5713 | 0.0740 | 0.3274 |

## Per-category

| cat | mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| carpet | single | 0.1 | 1 | joint_best.pt | pixel | 0.5152 | 0.5289 | 0.5614 | 0.8245 | 0.8153 | 0.8412 | 0.3555 | 0.0118 | 0.0731 |
| grid | single | 0.1 | 1 | joint_best.pt | pixel | 0.3977 | 0.4394 | 0.4060 | 0.6902 | 0.7237 | 0.6937 | 0.5275 | 0.0072 | 0.2054 |
| hazelnut | single | 0.1 | 1 | joint_best.pt | pixel | 0.4636 | 0.8982 | 0.8039 | 0.6374 | 0.9512 | 0.8985 | 0.8035 | 0.3085 | 0.7946 |
| screw | single | 0.1 | 1 | joint_best.pt | pixel | 0.2332 | 0.6063 | 0.5450 | 0.5920 | 0.8233 | 0.7781 | 0.8391 | 0.0091 | 0.4932 |
| transistor | single | 0.1 | 1 | joint_best.pt | pixel | 0.4308 | 0.3800 | 0.4025 | 0.4342 | 0.3316 | 0.3979 | 0.3308 | 0.0333 | 0.0708 |
