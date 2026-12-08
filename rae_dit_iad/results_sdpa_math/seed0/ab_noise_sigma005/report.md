# RAE-DiT IAD results (ab_noise_sigma005)

Aggregate = mean over categories. Image AUROC/AP reported for all three
aggregations (mean / max / top-1% pixel scores).

## Aggregate

| mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single | 0.05 | 1 | joint_best.pt | disc | 0.5472 | 0.4825 | 0.4800 | 0.7171 | 0.6617 | 0.6701 | 0.5154 | 0.0196 | 0.0854 |
| single | 0.05 | 1 | joint_best.pt | latent_cos | 0.4938 | 0.4800 | 0.4551 | 0.6644 | 0.6539 | 0.6384 | 0.4107 | 0.0166 | 0.1168 |
| single | 0.05 | 1 | joint_best.pt | pixel | 0.4223 | 0.5712 | 0.5513 | 0.6408 | 0.7311 | 0.7277 | 0.5826 | 0.0762 | 0.3433 |

## Per-category

| cat | mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| carpet | single | 0.05 | 1 | joint_best.pt | pixel | 0.5185 | 0.5181 | 0.5578 | 0.8242 | 0.8077 | 0.8357 | 0.3484 | 0.0116 | 0.0705 |
| carpet | single | 0.05 | 1 | joint_best.pt | latent_cos | 0.3961 | 0.5570 | 0.5329 | 0.7505 | 0.7989 | 0.7809 | 0.5273 | 0.0158 | 0.1054 |
| carpet | single | 0.05 | 1 | joint_best.pt | disc | 0.4767 | 0.4294 | 0.4097 | 0.7902 | 0.7420 | 0.7377 | 0.6733 | 0.0221 | 0.0774 |
| grid | single | 0.05 | 1 | joint_best.pt | pixel | 0.3968 | 0.4244 | 0.3952 | 0.6901 | 0.7270 | 0.6902 | 0.5373 | 0.0074 | 0.2153 |
| grid | single | 0.05 | 1 | joint_best.pt | latent_cos | 0.7661 | 0.4302 | 0.4453 | 0.8900 | 0.7134 | 0.7199 | 0.7264 | 0.0137 | 0.3421 |
| grid | single | 0.05 | 1 | joint_best.pt | disc | 0.4795 | 0.5146 | 0.5013 | 0.7162 | 0.7357 | 0.7184 | 0.4534 | 0.0057 | 0.0836 |
| hazelnut | single | 0.05 | 1 | joint_best.pt | pixel | 0.4857 | 0.9021 | 0.8154 | 0.6516 | 0.9524 | 0.9026 | 0.8409 | 0.3175 | 0.8155 |
| hazelnut | single | 0.05 | 1 | joint_best.pt | latent_cos | 0.4771 | 0.4843 | 0.4268 | 0.5996 | 0.6379 | 0.6062 | 0.2388 | 0.0130 | 0.0295 |
| hazelnut | single | 0.05 | 1 | joint_best.pt | disc | 0.7761 | 0.3989 | 0.3736 | 0.8608 | 0.5912 | 0.5851 | 0.6086 | 0.0248 | 0.0207 |
| screw | single | 0.05 | 1 | joint_best.pt | pixel | 0.2867 | 0.6354 | 0.5925 | 0.6116 | 0.8374 | 0.8134 | 0.8564 | 0.0113 | 0.5401 |
| screw | single | 0.05 | 1 | joint_best.pt | latent_cos | 0.4099 | 0.5446 | 0.4620 | 0.7004 | 0.7797 | 0.7360 | 0.1476 | 0.0014 | 0.0000 |
| screw | single | 0.05 | 1 | joint_best.pt | disc | 0.5114 | 0.5431 | 0.5454 | 0.7769 | 0.7859 | 0.7898 | 0.3714 | 0.0018 | 0.0672 |
| transistor | single | 0.05 | 1 | joint_best.pt | pixel | 0.4238 | 0.3758 | 0.3954 | 0.4264 | 0.3311 | 0.3967 | 0.3302 | 0.0334 | 0.0749 |
| transistor | single | 0.05 | 1 | joint_best.pt | latent_cos | 0.4196 | 0.3838 | 0.4088 | 0.3817 | 0.3398 | 0.3488 | 0.4133 | 0.0392 | 0.1068 |
| transistor | single | 0.05 | 1 | joint_best.pt | disc | 0.4921 | 0.5262 | 0.5700 | 0.4415 | 0.4537 | 0.5198 | 0.4703 | 0.0434 | 0.1784 |
