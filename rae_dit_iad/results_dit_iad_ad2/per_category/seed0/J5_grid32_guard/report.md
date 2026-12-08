# RAE-DiT IAD results (J5_grid32_guard)

Aggregate = mean over categories (ckpt = best / last). Image AUROC/AP reported
for all three aggregations (mean / max / top-1% pixel scores).

## Aggregate

| mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro | aupro_005 | px_f1max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single | 1.0 | 1 | best | dec_diff | 0.4725 | 0.5906 | 0.5906 | 0.7885 | 0.8323 | 0.8468 | 0.9376 | 0.2418 | 0.5047 | 0.1260 | 0.3384 |
| single | 1.0 | 1 | best | disc | 0.4342 | 0.6300 | 0.5983 | 0.7833 | 0.8721 | 0.8593 | 0.8578 | 0.1313 | 0.4734 | 0.1710 | 0.2274 |
| single | 1.0 | 1 | best | disc+gf | 0.4283 | 0.6323 | 0.5938 | 0.7806 | 0.8689 | 0.8570 | 0.8822 | 0.1463 | 0.4725 | 0.1451 | 0.2432 |
| single | 1.0 | 1 | best | fuse_disc | 0.4758 | 0.6394 | 0.5935 | 0.8052 | 0.8711 | 0.8601 | 0.9504 | 0.2895 | 0.5532 | 0.1717 | 0.3460 |
| single | 1.0 | 1 | best | fuse_disc+gf | 0.4742 | 0.5875 | 0.5633 | 0.8044 | 0.8603 | 0.8498 | 0.9577 | 0.3141 | 0.5698 | 0.1543 | 0.3605 |
| single | 1.0 | 1 | best | latent_cos | 0.7358 | 0.8371 | 0.8669 | 0.8916 | 0.9454 | 0.9570 | 0.9531 | 0.2038 | 0.6520 | 0.4418 | 0.3610 |
| single | 1.0 | 1 | best | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9982 | 0.9014 | 0.8184 | 0.4030 | 0.8376 |
| single | 1.0 | 1 | best | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9991 | 0.9434 | 0.9147 | 0.6434 | 0.8782 |

## Per-category

| cat | mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro | aupro_005 | px_f1max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | latent_cos | 0.7358 | 0.8200 | 0.8642 | 0.8916 | 0.9429 | 0.9567 | 0.9477 | 0.2053 | 0.6769 | 0.4634 | 0.3615 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | latent_cos | 0.7358 | 0.8292 | 0.8675 | 0.8916 | 0.9444 | 0.9578 | 0.9511 | 0.2081 | 0.6706 | 0.4567 | 0.3663 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | latent_cos | 0.7358 | 0.8433 | 0.8725 | 0.8916 | 0.9460 | 0.9591 | 0.9556 | 0.2077 | 0.6523 | 0.4416 | 0.3657 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | latent_cos | 0.7358 | 0.8558 | 0.8633 | 0.8916 | 0.9482 | 0.9544 | 0.9580 | 0.1940 | 0.6084 | 0.4055 | 0.3507 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | disc | 0.4342 | 0.6383 | 0.6025 | 0.7833 | 0.8799 | 0.8618 | 0.8421 | 0.1270 | 0.4782 | 0.1911 | 0.2225 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | disc | 0.4342 | 0.6325 | 0.6017 | 0.7833 | 0.8751 | 0.8609 | 0.8492 | 0.1292 | 0.4763 | 0.1849 | 0.2243 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | disc | 0.4342 | 0.6283 | 0.6042 | 0.7833 | 0.8705 | 0.8613 | 0.8616 | 0.1323 | 0.4733 | 0.1710 | 0.2259 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | disc | 0.4342 | 0.6208 | 0.5850 | 0.7833 | 0.8631 | 0.8531 | 0.8784 | 0.1367 | 0.4659 | 0.1369 | 0.2369 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | dec_diff | 0.4725 | 0.6608 | 0.6117 | 0.7885 | 0.8308 | 0.8554 | 0.9242 | 0.1972 | 0.4831 | 0.1206 | 0.3024 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | dec_diff | 0.4725 | 0.5533 | 0.5767 | 0.7885 | 0.8238 | 0.8457 | 0.9356 | 0.2566 | 0.5072 | 0.1287 | 0.3437 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | dec_diff | 0.4725 | 0.5608 | 0.5892 | 0.7885 | 0.8331 | 0.8467 | 0.9426 | 0.2652 | 0.5147 | 0.1343 | 0.3546 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | dec_diff | 0.4725 | 0.5875 | 0.5850 | 0.7885 | 0.8413 | 0.8395 | 0.9479 | 0.2482 | 0.5139 | 0.1202 | 0.3528 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | fuse_disc | 0.4758 | 0.6925 | 0.6217 | 0.8052 | 0.8765 | 0.8698 | 0.9403 | 0.2735 | 0.4735 | 0.1728 | 0.3383 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | fuse_disc | 0.4758 | 0.6683 | 0.6067 | 0.8052 | 0.8826 | 0.8643 | 0.9500 | 0.2896 | 0.5821 | 0.1900 | 0.3500 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | fuse_disc | 0.4758 | 0.6267 | 0.5883 | 0.8052 | 0.8713 | 0.8582 | 0.9552 | 0.2968 | 0.5884 | 0.1817 | 0.3505 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | fuse_disc | 0.4758 | 0.5700 | 0.5575 | 0.8052 | 0.8539 | 0.8481 | 0.9561 | 0.2982 | 0.5690 | 0.1422 | 0.3452 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | disc+gf | 0.4283 | 0.6417 | 0.6067 | 0.7806 | 0.8720 | 0.8632 | 0.8802 | 0.1504 | 0.4921 | 0.1742 | 0.2452 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | disc+gf | 0.4283 | 0.6400 | 0.6025 | 0.7806 | 0.8726 | 0.8614 | 0.8801 | 0.1469 | 0.4753 | 0.1540 | 0.2423 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | disc+gf | 0.4283 | 0.6383 | 0.5892 | 0.7806 | 0.8718 | 0.8545 | 0.8819 | 0.1445 | 0.4686 | 0.1429 | 0.2409 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | disc+gf | 0.4283 | 0.6092 | 0.5767 | 0.7806 | 0.8593 | 0.8490 | 0.8868 | 0.1432 | 0.4541 | 0.1091 | 0.2441 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | fuse_disc+gf | 0.4742 | 0.6000 | 0.5692 | 0.8044 | 0.8679 | 0.8525 | 0.9585 | 0.3250 | 0.5840 | 0.1706 | 0.3716 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | fuse_disc+gf | 0.4742 | 0.6042 | 0.5733 | 0.8044 | 0.8650 | 0.8534 | 0.9582 | 0.3168 | 0.5766 | 0.1623 | 0.3639 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | fuse_disc+gf | 0.4742 | 0.5842 | 0.5650 | 0.8044 | 0.8584 | 0.8506 | 0.9578 | 0.3102 | 0.5659 | 0.1527 | 0.3578 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | fuse_disc+gf | 0.4742 | 0.5617 | 0.5458 | 0.8044 | 0.8500 | 0.8426 | 0.9564 | 0.3043 | 0.5526 | 0.1316 | 0.3486 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9985 | 0.9108 | 0.8408 | 0.4814 | 0.8409 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9984 | 0.9093 | 0.8374 | 0.4624 | 0.8406 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9983 | 0.9041 | 0.8256 | 0.4120 | 0.8401 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9976 | 0.8814 | 0.7699 | 0.2561 | 0.8287 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9995 | 0.9623 | 0.9562 | 0.7729 | 0.8956 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9994 | 0.9585 | 0.9511 | 0.7422 | 0.8919 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9992 | 0.9455 | 0.9245 | 0.6550 | 0.8772 |
| fruit_jelly | single | 1.0 | 1 | fruit_jelly_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9984 | 0.9073 | 0.8270 | 0.4034 | 0.8480 |
