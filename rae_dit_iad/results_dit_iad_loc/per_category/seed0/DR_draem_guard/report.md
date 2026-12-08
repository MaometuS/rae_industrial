# RAE-DiT IAD results (DR_draem_guard)

Aggregate = mean over categories (ckpt = best / last). Image AUROC/AP reported
for all three aggregations (mean / max / top-1% pixel scores).

## Aggregate

| mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single | 1.0 | 1 | best | dec_diff | 0.3750 | 0.4304 | 0.3702 | 0.3965 | 0.3969 | 0.3814 | 0.2769 | 0.0307 | 0.0598 |
| single | 1.0 | 1 | best | draem | 0.7863 | 0.8585 | 0.8538 | 0.7979 | 0.8777 | 0.8786 | 0.7058 | 0.2817 | 0.5857 |
| single | 1.0 | 1 | best | draem+gf | 0.7863 | 0.8650 | 0.8481 | 0.7982 | 0.8657 | 0.8649 | 0.7969 | 0.3789 | 0.6515 |
| single | 1.0 | 1 | best | latent_cos | 0.3775 | 0.5887 | 0.5862 | 0.3490 | 0.4618 | 0.4773 | 0.3282 | 0.0431 | 0.3188 |
| single | 1.0 | 1 | best | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9995 | 0.9901 | 0.9885 |
| single | 1.0 | 1 | best | pixel | 0.6221 | 0.6608 | 0.6930 | 0.5924 | 0.6473 | 0.6664 | 0.7014 | 0.1517 | 0.5108 |

## Per-category

| cat | mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| transistor | single | 1.0 | 1 | transistor_best.pt | draem | 0.7863 | 0.8692 | 0.8571 | 0.7979 | 0.8759 | 0.8790 | 0.6736 | 0.2383 | 0.5538 |
| transistor | single | 1.0 | 1 | transistor_best.pt | draem | 0.7863 | 0.8667 | 0.8592 | 0.7979 | 0.8817 | 0.8827 | 0.6781 | 0.2497 | 0.5630 |
| transistor | single | 1.0 | 1 | transistor_best.pt | draem | 0.7863 | 0.8633 | 0.8558 | 0.7979 | 0.8873 | 0.8818 | 0.6887 | 0.2673 | 0.5769 |
| transistor | single | 1.0 | 1 | transistor_best.pt | draem | 0.7863 | 0.8504 | 0.8504 | 0.7979 | 0.8749 | 0.8785 | 0.7168 | 0.3009 | 0.6003 |
| transistor | single | 1.0 | 1 | transistor_best.pt | draem | 0.7863 | 0.8429 | 0.8467 | 0.7979 | 0.8688 | 0.8712 | 0.7718 | 0.3524 | 0.6346 |
| transistor | single | 1.0 | 1 | transistor_best.pt | draem+gf | 0.7863 | 0.8763 | 0.8533 | 0.7982 | 0.8658 | 0.8658 | 0.7784 | 0.3667 | 0.6436 |
| transistor | single | 1.0 | 1 | transistor_best.pt | draem+gf | 0.7863 | 0.8796 | 0.8537 | 0.7982 | 0.8677 | 0.8667 | 0.7829 | 0.3704 | 0.6464 |
| transistor | single | 1.0 | 1 | transistor_best.pt | draem+gf | 0.7863 | 0.8675 | 0.8487 | 0.7982 | 0.8636 | 0.8655 | 0.7896 | 0.3747 | 0.6492 |
| transistor | single | 1.0 | 1 | transistor_best.pt | draem+gf | 0.7863 | 0.8558 | 0.8425 | 0.7982 | 0.8655 | 0.8627 | 0.8044 | 0.3833 | 0.6546 |
| transistor | single | 1.0 | 1 | transistor_best.pt | draem+gf | 0.7863 | 0.8458 | 0.8421 | 0.7982 | 0.8660 | 0.8638 | 0.8289 | 0.3993 | 0.6637 |
| transistor | single | 1.0 | 1 | transistor_best.pt | latent_cos | 0.3775 | 0.5863 | 0.5917 | 0.3490 | 0.4478 | 0.4744 | 0.3345 | 0.0423 | 0.3163 |
| transistor | single | 1.0 | 1 | transistor_best.pt | latent_cos | 0.3775 | 0.5900 | 0.5913 | 0.3490 | 0.4520 | 0.4738 | 0.3340 | 0.0424 | 0.3167 |
| transistor | single | 1.0 | 1 | transistor_best.pt | latent_cos | 0.3775 | 0.5900 | 0.5904 | 0.3490 | 0.4598 | 0.4868 | 0.3324 | 0.0427 | 0.3179 |
| transistor | single | 1.0 | 1 | transistor_best.pt | latent_cos | 0.3775 | 0.5925 | 0.5929 | 0.3490 | 0.4775 | 0.4876 | 0.3268 | 0.0435 | 0.3212 |
| transistor | single | 1.0 | 1 | transistor_best.pt | latent_cos | 0.3775 | 0.5850 | 0.5646 | 0.3490 | 0.4718 | 0.4640 | 0.3135 | 0.0449 | 0.3219 |
| transistor | single | 1.0 | 1 | transistor_best.pt | pixel | 0.6221 | 0.6629 | 0.6688 | 0.5924 | 0.6333 | 0.6271 | 0.6535 | 0.1065 | 0.4370 |
| transistor | single | 1.0 | 1 | transistor_best.pt | pixel | 0.6221 | 0.6275 | 0.6875 | 0.5924 | 0.6446 | 0.6563 | 0.6732 | 0.1238 | 0.4816 |
| transistor | single | 1.0 | 1 | transistor_best.pt | pixel | 0.6221 | 0.6304 | 0.7013 | 0.5924 | 0.6254 | 0.6699 | 0.6918 | 0.1421 | 0.5156 |
| transistor | single | 1.0 | 1 | transistor_best.pt | pixel | 0.6221 | 0.7000 | 0.7108 | 0.5924 | 0.6586 | 0.6922 | 0.7253 | 0.1699 | 0.5537 |
| transistor | single | 1.0 | 1 | transistor_best.pt | pixel | 0.6221 | 0.6833 | 0.6967 | 0.5924 | 0.6746 | 0.6864 | 0.7630 | 0.2163 | 0.5659 |
| transistor | single | 1.0 | 1 | transistor_best.pt | dec_diff | 0.3750 | 0.4996 | 0.3342 | 0.3965 | 0.4503 | 0.3518 | 0.2964 | 0.0325 | 0.0823 |
| transistor | single | 1.0 | 1 | transistor_best.pt | dec_diff | 0.3750 | 0.4396 | 0.3588 | 0.3965 | 0.4015 | 0.3617 | 0.2891 | 0.0314 | 0.0722 |
| transistor | single | 1.0 | 1 | transistor_best.pt | dec_diff | 0.3750 | 0.3929 | 0.3767 | 0.3965 | 0.3665 | 0.3814 | 0.2824 | 0.0307 | 0.0637 |
| transistor | single | 1.0 | 1 | transistor_best.pt | dec_diff | 0.3750 | 0.4017 | 0.3862 | 0.3965 | 0.3639 | 0.3967 | 0.2691 | 0.0298 | 0.0499 |
| transistor | single | 1.0 | 1 | transistor_best.pt | dec_diff | 0.3750 | 0.4183 | 0.3954 | 0.3965 | 0.4023 | 0.4157 | 0.2473 | 0.0290 | 0.0308 |
| transistor | single | 1.0 | 1 | transistor_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9996 | 0.9916 | 0.9906 |
| transistor | single | 1.0 | 1 | transistor_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9996 | 0.9916 | 0.9906 |
| transistor | single | 1.0 | 1 | transistor_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9995 | 0.9914 | 0.9903 |
| transistor | single | 1.0 | 1 | transistor_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9995 | 0.9905 | 0.9889 |
| transistor | single | 1.0 | 1 | transistor_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9992 | 0.9855 | 0.9820 |
