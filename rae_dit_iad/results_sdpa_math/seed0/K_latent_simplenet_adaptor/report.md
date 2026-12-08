# RAE-DiT IAD results (K_latent_simplenet_adaptor)

Aggregate = mean over categories. Image AUROC/AP reported for all three
aggregations (mean / max / top-1% pixel scores).

## Aggregate

| mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single | 0.1 | 1 | joint_best.pt | disc | 0.5756 | 0.4852 | 0.4747 | 0.7370 | 0.6622 | 0.6620 | 0.4831 | 0.0178 | 0.0660 |
| single | 0.1 | 1 | joint_best.pt | latent_cos | 0.4879 | 0.4434 | 0.4488 | 0.6638 | 0.6373 | 0.6373 | 0.6452 | 0.0383 | 0.3627 |
| single | 0.1 | 1 | joint_best.pt | pixel | 0.4089 | 0.5700 | 0.5434 | 0.6347 | 0.7305 | 0.7217 | 0.5697 | 0.0752 | 0.3272 |

## Per-category

| cat | mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| carpet | single | 0.1 | 1 | joint_best.pt | pixel | 0.5044 | 0.5225 | 0.5506 | 0.8164 | 0.8118 | 0.8329 | 0.3479 | 0.0116 | 0.0696 |
| carpet | single | 0.1 | 1 | joint_best.pt | latent_cos | 0.5710 | 0.4647 | 0.4181 | 0.8344 | 0.7732 | 0.7472 | 0.8343 | 0.0726 | 0.5112 |
| carpet | single | 0.1 | 1 | joint_best.pt | disc | 0.5554 | 0.4466 | 0.4619 | 0.8250 | 0.7353 | 0.7551 | 0.6917 | 0.0235 | 0.0944 |
| grid | single | 0.1 | 1 | joint_best.pt | pixel | 0.3977 | 0.4386 | 0.4052 | 0.6894 | 0.7273 | 0.6928 | 0.5255 | 0.0072 | 0.2057 |
| grid | single | 0.1 | 1 | joint_best.pt | latent_cos | 0.8521 | 0.3743 | 0.5338 | 0.9324 | 0.6774 | 0.7450 | 0.8763 | 0.0387 | 0.6580 |
| grid | single | 0.1 | 1 | joint_best.pt | disc | 0.5313 | 0.5363 | 0.5230 | 0.7492 | 0.7525 | 0.7277 | 0.4333 | 0.0055 | 0.0842 |
| hazelnut | single | 0.1 | 1 | joint_best.pt | pixel | 0.4629 | 0.8950 | 0.8068 | 0.6367 | 0.9501 | 0.9006 | 0.8030 | 0.3146 | 0.7894 |
| hazelnut | single | 0.1 | 1 | joint_best.pt | latent_cos | 0.4011 | 0.4411 | 0.4361 | 0.5659 | 0.6031 | 0.5995 | 0.6357 | 0.0298 | 0.3667 |
| hazelnut | single | 0.1 | 1 | joint_best.pt | disc | 0.7725 | 0.4204 | 0.3618 | 0.8506 | 0.6099 | 0.5846 | 0.6322 | 0.0268 | 0.0345 |
| screw | single | 0.1 | 1 | joint_best.pt | pixel | 0.2480 | 0.6202 | 0.5561 | 0.5964 | 0.8338 | 0.7870 | 0.8418 | 0.0095 | 0.5013 |
| screw | single | 0.1 | 1 | joint_best.pt | latent_cos | 0.3005 | 0.5819 | 0.5144 | 0.6412 | 0.7898 | 0.7672 | 0.3793 | 0.0018 | 0.0752 |
| screw | single | 0.1 | 1 | joint_best.pt | disc | 0.4927 | 0.4950 | 0.4997 | 0.7752 | 0.7710 | 0.7697 | 0.3437 | 0.0017 | 0.0545 |
| transistor | single | 0.1 | 1 | joint_best.pt | pixel | 0.4317 | 0.3738 | 0.3983 | 0.4344 | 0.3293 | 0.3950 | 0.3301 | 0.0333 | 0.0698 |
| transistor | single | 0.1 | 1 | joint_best.pt | latent_cos | 0.3150 | 0.3550 | 0.3417 | 0.3449 | 0.3428 | 0.3274 | 0.5004 | 0.0483 | 0.2024 |
| transistor | single | 0.1 | 1 | joint_best.pt | disc | 0.5262 | 0.5279 | 0.5271 | 0.4849 | 0.4423 | 0.4728 | 0.3145 | 0.0316 | 0.0621 |
