# RAE-DiT IAD results (A_flow_matching)

Aggregate = mean over categories. Image AUROC/AP reported for all three
aggregations (mean / max / top-1% pixel scores).

## Aggregate

| mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single | 0.5 | 1 | joint_best.pt | latent_cos | 0.6394 | 0.7499 | 0.7878 | 0.7625 | 0.8238 | 0.8476 | 0.8568 | 0.2390 | 0.7420 |
| single | 0.5 | 1 | joint_best.pt | pixel | 0.4524 | 0.6001 | 0.5903 | 0.6521 | 0.7416 | 0.7346 | 0.6030 | 0.0746 | 0.3565 |

## Per-category

| cat | mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| carpet | single | 0.5 | 1 | joint_best.pt | pixel | 0.6437 | 0.6513 | 0.6661 | 0.8860 | 0.8755 | 0.8895 | 0.4565 | 0.0166 | 0.1240 |
| carpet | single | 0.5 | 1 | joint_best.pt | latent_cos | 0.7151 | 0.8022 | 0.8423 | 0.9032 | 0.9404 | 0.9535 | 0.9393 | 0.4186 | 0.8059 |
| grid | single | 0.5 | 1 | joint_best.pt | pixel | 0.4645 | 0.5029 | 0.4829 | 0.7219 | 0.7650 | 0.7432 | 0.5597 | 0.0079 | 0.1896 |
| grid | single | 0.5 | 1 | joint_best.pt | latent_cos | 0.8596 | 0.8956 | 0.9766 | 0.9501 | 0.9586 | 0.9917 | 0.9583 | 0.1326 | 0.8854 |
| hazelnut | single | 0.5 | 1 | joint_best.pt | pixel | 0.4514 | 0.8711 | 0.8179 | 0.6065 | 0.9277 | 0.8915 | 0.8145 | 0.3022 | 0.8317 |
| hazelnut | single | 0.5 | 1 | joint_best.pt | latent_cos | 0.7168 | 0.8132 | 0.8682 | 0.8322 | 0.8931 | 0.9315 | 0.9625 | 0.4429 | 0.8693 |
| screw | single | 0.5 | 1 | joint_best.pt | pixel | 0.2980 | 0.5831 | 0.5634 | 0.6205 | 0.7862 | 0.7674 | 0.8655 | 0.0136 | 0.5632 |
| screw | single | 0.5 | 1 | joint_best.pt | latent_cos | 0.4405 | 0.7067 | 0.7026 | 0.6867 | 0.8615 | 0.8717 | 0.9419 | 0.1475 | 0.7891 |
| transistor | single | 0.5 | 1 | joint_best.pt | pixel | 0.4046 | 0.3921 | 0.4212 | 0.4255 | 0.3536 | 0.3813 | 0.3188 | 0.0329 | 0.0742 |
| transistor | single | 0.5 | 1 | joint_best.pt | latent_cos | 0.4650 | 0.5317 | 0.5492 | 0.4402 | 0.4654 | 0.4896 | 0.4820 | 0.0532 | 0.3604 |
