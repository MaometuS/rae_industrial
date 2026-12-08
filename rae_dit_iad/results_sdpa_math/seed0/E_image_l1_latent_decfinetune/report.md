# RAE-DiT IAD results (E_image_l1_latent_decfinetune)

Aggregate = mean over categories. Image AUROC/AP reported for all three
aggregations (mean / max / top-1% pixel scores).

## Aggregate

| mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single | 0.1 | 1 | joint_best.pt | pixel | 0.4465 | 0.5745 | 0.5581 | 0.6748 | 0.7505 | 0.7424 | 0.7254 | 0.1429 | 0.4976 |

## Per-category

| cat | mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| carpet | single | 0.1 | 1 | joint_best.pt | pixel | 0.3407 | 0.4559 | 0.4310 | 0.6931 | 0.7616 | 0.7489 | 0.3517 | 0.0186 | 0.1091 |
| grid | single | 0.1 | 1 | joint_best.pt | pixel | 0.7937 | 0.7527 | 0.8680 | 0.9116 | 0.8807 | 0.9501 | 0.8294 | 0.0519 | 0.6464 |
| hazelnut | single | 0.1 | 1 | joint_best.pt | pixel | 0.5104 | 0.9229 | 0.8639 | 0.7221 | 0.9602 | 0.9272 | 0.9637 | 0.5273 | 0.9187 |
| screw | single | 0.1 | 1 | joint_best.pt | pixel | 0.0000 | 0.2125 | 0.1586 | 0.5340 | 0.6059 | 0.5836 | 0.8168 | 0.0119 | 0.4070 |
| transistor | single | 0.1 | 1 | joint_best.pt | pixel | 0.5879 | 0.5288 | 0.4688 | 0.5132 | 0.5442 | 0.5022 | 0.6654 | 0.1047 | 0.4070 |
