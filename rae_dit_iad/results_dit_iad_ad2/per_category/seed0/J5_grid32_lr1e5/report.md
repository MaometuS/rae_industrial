# RAE-DiT IAD results (J5_grid32_lr1e5)

Aggregate = mean over categories (ckpt = best / last). Image AUROC/AP reported
for all three aggregations (mean / max / top-1% pixel scores).

## Aggregate

| mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro | aupro_005 | px_f1max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single | 1.0 | 1 | best | dec_diff | 0.3050 | 0.5131 | 0.4525 | 0.6906 | 0.7908 | 0.7831 | 0.9187 | 0.1937 | 0.4485 | 0.0867 | 0.2827 |
| single | 1.0 | 1 | best | disc | 0.3858 | 0.5227 | 0.4562 | 0.7655 | 0.8157 | 0.7870 | 0.8623 | 0.0900 | 0.3419 | 0.0740 | 0.1706 |
| single | 1.0 | 1 | best | disc+gf | 0.3858 | 0.4865 | 0.4385 | 0.7650 | 0.8018 | 0.7784 | 0.8764 | 0.1036 | 0.3373 | 0.0666 | 0.1986 |
| single | 1.0 | 1 | best | fuse_disc | 0.3675 | 0.5042 | 0.4479 | 0.7450 | 0.8116 | 0.7914 | 0.9359 | 0.2689 | 0.4668 | 0.1053 | 0.3273 |
| single | 1.0 | 1 | best | fuse_disc+gf | 0.3675 | 0.4512 | 0.4288 | 0.7450 | 0.7923 | 0.7845 | 0.9448 | 0.3013 | 0.4646 | 0.1053 | 0.3481 |
| single | 1.0 | 1 | best | latent_cos | 0.7200 | 0.8548 | 0.8531 | 0.8752 | 0.9484 | 0.9461 | 0.9475 | 0.1668 | 0.6663 | 0.4248 | 0.3119 |
| single | 1.0 | 1 | best | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9982 | 0.9014 | 0.8184 | 0.4030 | 0.8376 |
| single | 1.0 | 1 | best | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9991 | 0.9434 | 0.9147 | 0.6434 | 0.8782 |

## Per-category

| cat | mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro | aupro_005 | px_f1max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | latent_cos | 0.7200 | 0.8575 | 0.8550 | 0.8752 | 0.9522 | 0.9485 | 0.9405 | 0.1639 | 0.6956 | 0.4479 | 0.2995 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | latent_cos | 0.7200 | 0.8583 | 0.8575 | 0.8752 | 0.9523 | 0.9491 | 0.9448 | 0.1680 | 0.6884 | 0.4421 | 0.3090 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | latent_cos | 0.7200 | 0.8533 | 0.8517 | 0.8752 | 0.9482 | 0.9450 | 0.9505 | 0.1709 | 0.6686 | 0.4249 | 0.3197 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | latent_cos | 0.7200 | 0.8500 | 0.8483 | 0.8752 | 0.9408 | 0.9419 | 0.9541 | 0.1645 | 0.6124 | 0.3843 | 0.3195 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | disc | 0.3858 | 0.5592 | 0.4675 | 0.7655 | 0.8348 | 0.7926 | 0.8536 | 0.0853 | 0.3490 | 0.0822 | 0.1594 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | disc | 0.3858 | 0.5408 | 0.4667 | 0.7655 | 0.8250 | 0.7919 | 0.8574 | 0.0874 | 0.3460 | 0.0799 | 0.1624 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | disc | 0.3858 | 0.5167 | 0.4592 | 0.7655 | 0.8114 | 0.7874 | 0.8640 | 0.0910 | 0.3391 | 0.0724 | 0.1714 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | disc | 0.3858 | 0.4742 | 0.4317 | 0.7655 | 0.7917 | 0.7759 | 0.8741 | 0.0964 | 0.3336 | 0.0613 | 0.1890 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | dec_diff | 0.3050 | 0.6508 | 0.5192 | 0.6906 | 0.8249 | 0.8085 | 0.9025 | 0.1436 | 0.4268 | 0.0815 | 0.2539 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | dec_diff | 0.3050 | 0.5067 | 0.4508 | 0.6906 | 0.7817 | 0.7831 | 0.9156 | 0.2038 | 0.4439 | 0.0866 | 0.2943 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | dec_diff | 0.3050 | 0.4617 | 0.4317 | 0.6906 | 0.7758 | 0.7761 | 0.9244 | 0.2181 | 0.4567 | 0.0940 | 0.2984 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | dec_diff | 0.3050 | 0.4333 | 0.4083 | 0.6906 | 0.7808 | 0.7648 | 0.9324 | 0.2094 | 0.4667 | 0.0848 | 0.2844 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | fuse_disc | 0.3675 | 0.6317 | 0.4817 | 0.7450 | 0.8685 | 0.8081 | 0.9237 | 0.2427 | 0.4494 | 0.1077 | 0.3103 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | fuse_disc | 0.3675 | 0.5133 | 0.4533 | 0.7450 | 0.8124 | 0.7929 | 0.9344 | 0.2651 | 0.4707 | 0.1054 | 0.3256 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | fuse_disc | 0.3675 | 0.4500 | 0.4383 | 0.7450 | 0.7880 | 0.7862 | 0.9405 | 0.2783 | 0.4776 | 0.1063 | 0.3340 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | fuse_disc | 0.3675 | 0.4217 | 0.4183 | 0.7450 | 0.7776 | 0.7785 | 0.9451 | 0.2895 | 0.4694 | 0.1017 | 0.3391 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | disc+gf | 0.3858 | 0.5083 | 0.4475 | 0.7650 | 0.8147 | 0.7815 | 0.8753 | 0.1065 | 0.3508 | 0.0760 | 0.1996 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | disc+gf | 0.3858 | 0.5017 | 0.4483 | 0.7650 | 0.8098 | 0.7817 | 0.8749 | 0.1042 | 0.3359 | 0.0696 | 0.1976 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | disc+gf | 0.3858 | 0.4842 | 0.4392 | 0.7650 | 0.7990 | 0.7790 | 0.8760 | 0.1024 | 0.3322 | 0.0658 | 0.1973 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | disc+gf | 0.3858 | 0.4517 | 0.4192 | 0.7650 | 0.7837 | 0.7715 | 0.8795 | 0.1013 | 0.3300 | 0.0550 | 0.1998 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | fuse_disc+gf | 0.3675 | 0.4908 | 0.4367 | 0.7450 | 0.8075 | 0.7878 | 0.9439 | 0.3078 | 0.4677 | 0.1174 | 0.3555 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | fuse_disc+gf | 0.3675 | 0.4500 | 0.4317 | 0.7450 | 0.7916 | 0.7850 | 0.9440 | 0.3017 | 0.4636 | 0.1073 | 0.3496 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | fuse_disc+gf | 0.3675 | 0.4392 | 0.4283 | 0.7450 | 0.7879 | 0.7844 | 0.9447 | 0.2978 | 0.4633 | 0.1028 | 0.3460 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | fuse_disc+gf | 0.3675 | 0.4250 | 0.4183 | 0.7450 | 0.7820 | 0.7806 | 0.9465 | 0.2981 | 0.4638 | 0.0939 | 0.3414 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9985 | 0.9108 | 0.8408 | 0.4814 | 0.8409 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9984 | 0.9093 | 0.8374 | 0.4624 | 0.8406 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9983 | 0.9041 | 0.8256 | 0.4120 | 0.8401 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9976 | 0.8814 | 0.7699 | 0.2561 | 0.8287 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9995 | 0.9623 | 0.9562 | 0.7729 | 0.8956 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9994 | 0.9585 | 0.9511 | 0.7422 | 0.8919 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9992 | 0.9455 | 0.9245 | 0.6550 | 0.8772 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9984 | 0.9073 | 0.8270 | 0.4034 | 0.8480 |
