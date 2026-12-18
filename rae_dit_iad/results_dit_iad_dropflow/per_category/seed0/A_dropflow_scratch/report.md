# RAE-DiT IAD results (A_dropflow_scratch)

Aggregate = mean over categories (ckpt = best / last). Image AUROC/AP reported
for all three aggregations (mean / max / top-1% pixel scores).

## Aggregate

| mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 0.2 | 1 | best | latent_cos | 0.8623 | 0.9575 | 0.9588 | 0.8960 | 0.9804 | 0.9806 | 0.9593 | 0.3662 | 0.8119 |
| clean | 0.5 | 1 | best | latent_cos | 0.8606 | 0.9587 | 0.9603 | 0.8954 | 0.9812 | 0.9824 | 0.9586 | 0.3709 | 0.8135 |
| clean | 0.7 | 1 | best | latent_cos | 0.8609 | 0.9578 | 0.9596 | 0.8956 | 0.9806 | 0.9824 | 0.9580 | 0.3712 | 0.8118 |
| clean | 0.9 | 1 | best | latent_cos | 0.8612 | 0.9563 | 0.9580 | 0.8965 | 0.9797 | 0.9819 | 0.9581 | 0.3707 | 0.8112 |
| multi | 0.2 | 4 | best | latent_cos | 0.8031 | 0.8309 | 0.8475 | 0.8657 | 0.8854 | 0.9079 | 0.9047 | 0.2926 | 0.7092 |
| multi | 0.5 | 4 | best | latent_cos | 0.7975 | 0.8386 | 0.8471 | 0.8604 | 0.8977 | 0.9085 | 0.9089 | 0.3200 | 0.7341 |
| multi | 0.7 | 4 | best | latent_cos | 0.8018 | 0.8233 | 0.8412 | 0.8618 | 0.8805 | 0.9026 | 0.9160 | 0.3408 | 0.7559 |
| multi | 0.9 | 4 | best | latent_cos | 0.7939 | 0.8010 | 0.8223 | 0.8568 | 0.8738 | 0.8910 | 0.9172 | 0.3575 | 0.7687 |
| single | 0.2 | 1 | best | latent_cos | 0.7902 | 0.7757 | 0.7986 | 0.8581 | 0.8511 | 0.8792 | 0.8749 | 0.2377 | 0.5968 |
| single | 0.5 | 1 | best | latent_cos | 0.7967 | 0.8017 | 0.8204 | 0.8591 | 0.8760 | 0.8901 | 0.8625 | 0.2848 | 0.6480 |
| single | 0.7 | 1 | best | latent_cos | 0.7999 | 0.8137 | 0.8351 | 0.8597 | 0.8853 | 0.9035 | 0.8784 | 0.3136 | 0.6901 |
| single | 0.9 | 1 | best | latent_cos | 0.7867 | 0.8158 | 0.8342 | 0.8582 | 0.8804 | 0.8987 | 0.9006 | 0.3480 | 0.7472 |

## Per-category

| cat | mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| screw | clean | 0.2 | 1 | screw_best.pt | latent_cos | 0.8149 | 0.9283 | 0.9276 | 0.8992 | 0.9745 | 0.9719 | 0.9667 | 0.2585 | 0.8602 |
| screw | clean | 0.2 | 1 | screw_best.pt | latent_cos | 0.8149 | 0.9272 | 0.9260 | 0.8992 | 0.9741 | 0.9709 | 0.9669 | 0.2575 | 0.8593 |
| screw | clean | 0.2 | 1 | screw_best.pt | latent_cos | 0.8149 | 0.9219 | 0.9231 | 0.8992 | 0.9712 | 0.9693 | 0.9668 | 0.2524 | 0.8572 |
| screw | clean | 0.2 | 1 | screw_best.pt | latent_cos | 0.8149 | 0.9143 | 0.9141 | 0.8992 | 0.9665 | 0.9645 | 0.9634 | 0.2182 | 0.8419 |
| screw | clean | 0.5 | 1 | screw_best.pt | latent_cos | 0.8112 | 0.9297 | 0.9283 | 0.8976 | 0.9751 | 0.9724 | 0.9652 | 0.2605 | 0.8578 |
| screw | clean | 0.5 | 1 | screw_best.pt | latent_cos | 0.8112 | 0.9289 | 0.9279 | 0.8976 | 0.9746 | 0.9720 | 0.9654 | 0.2595 | 0.8571 |
| screw | clean | 0.5 | 1 | screw_best.pt | latent_cos | 0.8112 | 0.9238 | 0.9244 | 0.8976 | 0.9721 | 0.9700 | 0.9654 | 0.2542 | 0.8544 |
| screw | clean | 0.5 | 1 | screw_best.pt | latent_cos | 0.8112 | 0.9156 | 0.9156 | 0.8976 | 0.9671 | 0.9650 | 0.9620 | 0.2203 | 0.8382 |
| screw | clean | 0.7 | 1 | screw_best.pt | latent_cos | 0.8102 | 0.9295 | 0.9274 | 0.8967 | 0.9750 | 0.9723 | 0.9644 | 0.2609 | 0.8554 |
| screw | clean | 0.7 | 1 | screw_best.pt | latent_cos | 0.8102 | 0.9283 | 0.9256 | 0.8967 | 0.9745 | 0.9713 | 0.9646 | 0.2599 | 0.8550 |
| screw | clean | 0.7 | 1 | screw_best.pt | latent_cos | 0.8102 | 0.9229 | 0.9229 | 0.8967 | 0.9719 | 0.9697 | 0.9646 | 0.2545 | 0.8521 |
| screw | clean | 0.7 | 1 | screw_best.pt | latent_cos | 0.8102 | 0.9145 | 0.9127 | 0.8967 | 0.9668 | 0.9641 | 0.9611 | 0.2207 | 0.8355 |
| screw | clean | 0.9 | 1 | screw_best.pt | latent_cos | 0.8082 | 0.9279 | 0.9252 | 0.8956 | 0.9746 | 0.9718 | 0.9655 | 0.2627 | 0.8568 |
| screw | clean | 0.9 | 1 | screw_best.pt | latent_cos | 0.8082 | 0.9268 | 0.9240 | 0.8956 | 0.9742 | 0.9711 | 0.9657 | 0.2618 | 0.8564 |
| screw | clean | 0.9 | 1 | screw_best.pt | latent_cos | 0.8082 | 0.9217 | 0.9192 | 0.8956 | 0.9719 | 0.9687 | 0.9657 | 0.2564 | 0.8548 |
| screw | clean | 0.9 | 1 | screw_best.pt | latent_cos | 0.8082 | 0.9113 | 0.9082 | 0.8956 | 0.9659 | 0.9630 | 0.9625 | 0.2225 | 0.8396 |
| screw | multi | 0.2 | 4 | screw_best.pt | latent_cos | 0.8077 | 0.9301 | 0.9283 | 0.8959 | 0.9751 | 0.9724 | 0.9635 | 0.2618 | 0.8536 |
| screw | multi | 0.2 | 4 | screw_best.pt | latent_cos | 0.8077 | 0.9272 | 0.9266 | 0.8959 | 0.9739 | 0.9716 | 0.9637 | 0.2609 | 0.8531 |
| screw | multi | 0.2 | 4 | screw_best.pt | latent_cos | 0.8077 | 0.9233 | 0.9244 | 0.8959 | 0.9720 | 0.9704 | 0.9637 | 0.2555 | 0.8499 |
| screw | multi | 0.2 | 4 | screw_best.pt | latent_cos | 0.8077 | 0.9178 | 0.9139 | 0.8959 | 0.9682 | 0.9642 | 0.9602 | 0.2198 | 0.8342 |
| screw | multi | 0.2 | 4 | screw_best.pt | latent_cos | 0.6073 | 0.5804 | 0.6003 | 0.7979 | 0.7898 | 0.8120 | 0.8522 | 0.0614 | 0.5945 |
| screw | multi | 0.2 | 4 | screw_best.pt | latent_cos | 0.6073 | 0.5932 | 0.6075 | 0.7979 | 0.7972 | 0.8163 | 0.8530 | 0.0649 | 0.5971 |
| screw | multi | 0.2 | 4 | screw_best.pt | latent_cos | 0.6073 | 0.6036 | 0.6194 | 0.7979 | 0.8055 | 0.8236 | 0.8535 | 0.0717 | 0.6013 |
| screw | multi | 0.2 | 4 | screw_best.pt | latent_cos | 0.6073 | 0.6251 | 0.6421 | 0.7979 | 0.8250 | 0.8371 | 0.8499 | 0.0818 | 0.5984 |
| screw | multi | 0.5 | 4 | screw_best.pt | latent_cos | 0.8020 | 0.9297 | 0.9285 | 0.8930 | 0.9742 | 0.9727 | 0.9593 | 0.2691 | 0.8464 |
| screw | multi | 0.5 | 4 | screw_best.pt | latent_cos | 0.8020 | 0.9285 | 0.9272 | 0.8930 | 0.9739 | 0.9721 | 0.9595 | 0.2681 | 0.8459 |
| screw | multi | 0.5 | 4 | screw_best.pt | latent_cos | 0.8020 | 0.9240 | 0.9238 | 0.8930 | 0.9719 | 0.9700 | 0.9595 | 0.2623 | 0.8431 |
| screw | multi | 0.5 | 4 | screw_best.pt | latent_cos | 0.8020 | 0.9176 | 0.9129 | 0.8930 | 0.9675 | 0.9644 | 0.9559 | 0.2263 | 0.8278 |
| screw | multi | 0.5 | 4 | screw_best.pt | latent_cos | 0.5858 | 0.5735 | 0.5714 | 0.7738 | 0.8046 | 0.7996 | 0.8082 | 0.0335 | 0.5349 |
| screw | multi | 0.5 | 4 | screw_best.pt | latent_cos | 0.5858 | 0.5696 | 0.5694 | 0.7738 | 0.8039 | 0.8012 | 0.8091 | 0.0343 | 0.5372 |
| screw | multi | 0.5 | 4 | screw_best.pt | latent_cos | 0.5858 | 0.5628 | 0.5636 | 0.7738 | 0.8042 | 0.7989 | 0.8107 | 0.0349 | 0.5410 |
| screw | multi | 0.5 | 4 | screw_best.pt | latent_cos | 0.5858 | 0.5395 | 0.5602 | 0.7738 | 0.7914 | 0.8027 | 0.8104 | 0.0315 | 0.5367 |
| screw | multi | 0.7 | 4 | screw_best.pt | latent_cos | 0.8006 | 0.9223 | 0.9256 | 0.8923 | 0.9694 | 0.9705 | 0.9558 | 0.2689 | 0.8423 |
| screw | multi | 0.7 | 4 | screw_best.pt | latent_cos | 0.8006 | 0.9219 | 0.9238 | 0.8923 | 0.9691 | 0.9697 | 0.9561 | 0.2683 | 0.8418 |
| screw | multi | 0.7 | 4 | screw_best.pt | latent_cos | 0.8006 | 0.9188 | 0.9213 | 0.8923 | 0.9682 | 0.9686 | 0.9562 | 0.2634 | 0.8389 |
| screw | multi | 0.7 | 4 | screw_best.pt | latent_cos | 0.8006 | 0.9123 | 0.9125 | 0.8923 | 0.9649 | 0.9635 | 0.9525 | 0.2258 | 0.8234 |
| screw | multi | 0.7 | 4 | screw_best.pt | latent_cos | 0.5919 | 0.5411 | 0.5583 | 0.7727 | 0.7709 | 0.7864 | 0.8164 | 0.0185 | 0.5483 |
| screw | multi | 0.7 | 4 | screw_best.pt | latent_cos | 0.5919 | 0.5489 | 0.5556 | 0.7727 | 0.7780 | 0.7853 | 0.8174 | 0.0184 | 0.5501 |
| screw | multi | 0.7 | 4 | screw_best.pt | latent_cos | 0.5919 | 0.5509 | 0.5548 | 0.7727 | 0.7801 | 0.7856 | 0.8191 | 0.0179 | 0.5519 |
| screw | multi | 0.7 | 4 | screw_best.pt | latent_cos | 0.5919 | 0.5446 | 0.5515 | 0.7727 | 0.7815 | 0.7836 | 0.8190 | 0.0157 | 0.5415 |
| screw | multi | 0.9 | 4 | screw_best.pt | latent_cos | 0.7788 | 0.9074 | 0.9162 | 0.8789 | 0.9633 | 0.9669 | 0.9433 | 0.2600 | 0.8219 |
| screw | multi | 0.9 | 4 | screw_best.pt | latent_cos | 0.7788 | 0.9080 | 0.9151 | 0.8789 | 0.9632 | 0.9661 | 0.9436 | 0.2598 | 0.8215 |
| screw | multi | 0.9 | 4 | screw_best.pt | latent_cos | 0.7788 | 0.9057 | 0.9141 | 0.8789 | 0.9617 | 0.9652 | 0.9435 | 0.2555 | 0.8195 |
| screw | multi | 0.9 | 4 | screw_best.pt | latent_cos | 0.7788 | 0.8959 | 0.9051 | 0.8789 | 0.9564 | 0.9608 | 0.9391 | 0.2148 | 0.8054 |
| screw | multi | 0.9 | 4 | screw_best.pt | latent_cos | 0.5749 | 0.4960 | 0.4995 | 0.7562 | 0.7606 | 0.7527 | 0.8279 | 0.0118 | 0.5667 |
| screw | multi | 0.9 | 4 | screw_best.pt | latent_cos | 0.5749 | 0.4899 | 0.4987 | 0.7562 | 0.7573 | 0.7530 | 0.8283 | 0.0116 | 0.5670 |
| screw | multi | 0.9 | 4 | screw_best.pt | latent_cos | 0.5749 | 0.4788 | 0.4911 | 0.7562 | 0.7492 | 0.7509 | 0.8285 | 0.0113 | 0.5652 |
| screw | multi | 0.9 | 4 | screw_best.pt | latent_cos | 0.5749 | 0.4698 | 0.4878 | 0.7562 | 0.7427 | 0.7478 | 0.8246 | 0.0102 | 0.5470 |
| screw | single | 0.2 | 1 | screw_best.pt | latent_cos | 0.8088 | 0.9311 | 0.9291 | 0.8967 | 0.9755 | 0.9729 | 0.9628 | 0.2622 | 0.8503 |
| screw | single | 0.2 | 1 | screw_best.pt | latent_cos | 0.8088 | 0.9299 | 0.9285 | 0.8967 | 0.9750 | 0.9724 | 0.9630 | 0.2613 | 0.8498 |
| screw | single | 0.2 | 1 | screw_best.pt | latent_cos | 0.8088 | 0.9229 | 0.9254 | 0.8967 | 0.9720 | 0.9709 | 0.9630 | 0.2558 | 0.8470 |
| screw | single | 0.2 | 1 | screw_best.pt | latent_cos | 0.8088 | 0.9201 | 0.9137 | 0.8967 | 0.9693 | 0.9644 | 0.9595 | 0.2205 | 0.8313 |
| screw | single | 0.2 | 1 | screw_best.pt | latent_cos | 0.5632 | 0.4064 | 0.4353 | 0.7738 | 0.7150 | 0.7238 | 0.8103 | 0.0149 | 0.4184 |
| screw | single | 0.2 | 1 | screw_best.pt | latent_cos | 0.5632 | 0.4103 | 0.4396 | 0.7738 | 0.7198 | 0.7278 | 0.8090 | 0.0152 | 0.4199 |
| screw | single | 0.2 | 1 | screw_best.pt | latent_cos | 0.5632 | 0.4196 | 0.4446 | 0.7738 | 0.7308 | 0.7319 | 0.8042 | 0.0156 | 0.4207 |
| screw | single | 0.2 | 1 | screw_best.pt | latent_cos | 0.5632 | 0.4472 | 0.4808 | 0.7738 | 0.7462 | 0.7549 | 0.7892 | 0.0162 | 0.4155 |
| screw | single | 0.5 | 1 | screw_best.pt | latent_cos | 0.8034 | 0.9283 | 0.9295 | 0.8940 | 0.9743 | 0.9733 | 0.9593 | 0.2721 | 0.8434 |
| screw | single | 0.5 | 1 | screw_best.pt | latent_cos | 0.8034 | 0.9268 | 0.9285 | 0.8940 | 0.9735 | 0.9727 | 0.9596 | 0.2714 | 0.8424 |
| screw | single | 0.5 | 1 | screw_best.pt | latent_cos | 0.8034 | 0.9248 | 0.9250 | 0.8940 | 0.9722 | 0.9709 | 0.9596 | 0.2658 | 0.8400 |
| screw | single | 0.5 | 1 | screw_best.pt | latent_cos | 0.8034 | 0.9178 | 0.9139 | 0.8940 | 0.9675 | 0.9647 | 0.9557 | 0.2316 | 0.8251 |
| screw | single | 0.5 | 1 | screw_best.pt | latent_cos | 0.5860 | 0.5030 | 0.5013 | 0.7852 | 0.7694 | 0.7677 | 0.7222 | 0.0168 | 0.3681 |
| screw | single | 0.5 | 1 | screw_best.pt | latent_cos | 0.5860 | 0.4899 | 0.4978 | 0.7852 | 0.7701 | 0.7667 | 0.7236 | 0.0170 | 0.3706 |
| screw | single | 0.5 | 1 | screw_best.pt | latent_cos | 0.5860 | 0.4776 | 0.4929 | 0.7852 | 0.7641 | 0.7669 | 0.7258 | 0.0168 | 0.3764 |
| screw | single | 0.5 | 1 | screw_best.pt | latent_cos | 0.5860 | 0.4692 | 0.4899 | 0.7852 | 0.7640 | 0.7677 | 0.7301 | 0.0152 | 0.3879 |
| screw | single | 0.7 | 1 | screw_best.pt | latent_cos | 0.8014 | 0.9117 | 0.9186 | 0.8889 | 0.9657 | 0.9674 | 0.9547 | 0.2701 | 0.8367 |
| screw | single | 0.7 | 1 | screw_best.pt | latent_cos | 0.8014 | 0.9135 | 0.9174 | 0.8889 | 0.9664 | 0.9669 | 0.9550 | 0.2696 | 0.8365 |
| screw | single | 0.7 | 1 | screw_best.pt | latent_cos | 0.8014 | 0.9129 | 0.9154 | 0.8889 | 0.9656 | 0.9655 | 0.9551 | 0.2645 | 0.8336 |
| screw | single | 0.7 | 1 | screw_best.pt | latent_cos | 0.8014 | 0.9049 | 0.9088 | 0.8889 | 0.9613 | 0.9625 | 0.9513 | 0.2284 | 0.8181 |
| screw | single | 0.7 | 1 | screw_best.pt | latent_cos | 0.5878 | 0.5374 | 0.5579 | 0.7793 | 0.7986 | 0.8038 | 0.7300 | 0.0105 | 0.4119 |
| screw | single | 0.7 | 1 | screw_best.pt | latent_cos | 0.5878 | 0.5347 | 0.5552 | 0.7793 | 0.8010 | 0.8027 | 0.7327 | 0.0105 | 0.4146 |
| screw | single | 0.7 | 1 | screw_best.pt | latent_cos | 0.5878 | 0.5347 | 0.5579 | 0.7793 | 0.7981 | 0.8046 | 0.7386 | 0.0103 | 0.4222 |
| screw | single | 0.7 | 1 | screw_best.pt | latent_cos | 0.5878 | 0.5544 | 0.5696 | 0.7793 | 0.8055 | 0.8100 | 0.7511 | 0.0100 | 0.4418 |
| screw | single | 0.9 | 1 | screw_best.pt | latent_cos | 0.7786 | 0.8981 | 0.9110 | 0.8791 | 0.9620 | 0.9662 | 0.9415 | 0.2529 | 0.8172 |
| screw | single | 0.9 | 1 | screw_best.pt | latent_cos | 0.7786 | 0.8990 | 0.9125 | 0.8791 | 0.9616 | 0.9666 | 0.9419 | 0.2523 | 0.8171 |
| screw | single | 0.9 | 1 | screw_best.pt | latent_cos | 0.7786 | 0.9008 | 0.9110 | 0.8791 | 0.9620 | 0.9656 | 0.9422 | 0.2482 | 0.8157 |
| screw | single | 0.9 | 1 | screw_best.pt | latent_cos | 0.7786 | 0.8881 | 0.9010 | 0.8791 | 0.9549 | 0.9593 | 0.9388 | 0.2130 | 0.8017 |
| screw | single | 0.9 | 1 | screw_best.pt | latent_cos | 0.5501 | 0.5698 | 0.5608 | 0.7621 | 0.7918 | 0.7827 | 0.7758 | 0.0098 | 0.5145 |
| screw | single | 0.9 | 1 | screw_best.pt | latent_cos | 0.5501 | 0.5671 | 0.5593 | 0.7621 | 0.7898 | 0.7826 | 0.7768 | 0.0098 | 0.5149 |
| screw | single | 0.9 | 1 | screw_best.pt | latent_cos | 0.5501 | 0.5667 | 0.5569 | 0.7621 | 0.7866 | 0.7808 | 0.7788 | 0.0096 | 0.5140 |
| screw | single | 0.9 | 1 | screw_best.pt | latent_cos | 0.5501 | 0.5526 | 0.5513 | 0.7621 | 0.7795 | 0.7803 | 0.7809 | 0.0090 | 0.4994 |
| transistor | clean | 0.2 | 1 | transistor_best.pt | latent_cos | 0.9096 | 0.9904 | 0.9946 | 0.8928 | 0.9873 | 0.9917 | 0.9500 | 0.4788 | 0.7604 |
| transistor | clean | 0.2 | 1 | transistor_best.pt | latent_cos | 0.9096 | 0.9917 | 0.9946 | 0.8928 | 0.9888 | 0.9917 | 0.9509 | 0.4811 | 0.7631 |
| transistor | clean | 0.2 | 1 | transistor_best.pt | latent_cos | 0.9096 | 0.9925 | 0.9950 | 0.8928 | 0.9900 | 0.9923 | 0.9528 | 0.4863 | 0.7696 |
| transistor | clean | 0.2 | 1 | transistor_best.pt | latent_cos | 0.9096 | 0.9933 | 0.9950 | 0.8928 | 0.9905 | 0.9923 | 0.9567 | 0.4971 | 0.7836 |
| transistor | clean | 0.5 | 1 | transistor_best.pt | latent_cos | 0.9100 | 0.9917 | 0.9962 | 0.8932 | 0.9888 | 0.9944 | 0.9501 | 0.4855 | 0.7658 |
| transistor | clean | 0.5 | 1 | transistor_best.pt | latent_cos | 0.9100 | 0.9917 | 0.9967 | 0.8932 | 0.9885 | 0.9950 | 0.9510 | 0.4880 | 0.7687 |
| transistor | clean | 0.5 | 1 | transistor_best.pt | latent_cos | 0.9100 | 0.9942 | 0.9967 | 0.8932 | 0.9920 | 0.9950 | 0.9530 | 0.4937 | 0.7755 |
| transistor | clean | 0.5 | 1 | transistor_best.pt | latent_cos | 0.9100 | 0.9942 | 0.9971 | 0.8932 | 0.9916 | 0.9957 | 0.9569 | 0.5056 | 0.7901 |
| transistor | clean | 0.7 | 1 | transistor_best.pt | latent_cos | 0.9117 | 0.9912 | 0.9971 | 0.8946 | 0.9883 | 0.9957 | 0.9495 | 0.4854 | 0.7648 |
| transistor | clean | 0.7 | 1 | transistor_best.pt | latent_cos | 0.9117 | 0.9908 | 0.9971 | 0.8946 | 0.9881 | 0.9957 | 0.9505 | 0.4880 | 0.7676 |
| transistor | clean | 0.7 | 1 | transistor_best.pt | latent_cos | 0.9117 | 0.9925 | 0.9967 | 0.8946 | 0.9900 | 0.9950 | 0.9525 | 0.4937 | 0.7744 |
| transistor | clean | 0.7 | 1 | transistor_best.pt | latent_cos | 0.9117 | 0.9929 | 0.9971 | 0.8946 | 0.9898 | 0.9957 | 0.9566 | 0.5061 | 0.7893 |
| transistor | clean | 0.9 | 1 | transistor_best.pt | latent_cos | 0.9142 | 0.9892 | 0.9967 | 0.8973 | 0.9858 | 0.9951 | 0.9484 | 0.4825 | 0.7613 |
| transistor | clean | 0.9 | 1 | transistor_best.pt | latent_cos | 0.9142 | 0.9900 | 0.9967 | 0.8973 | 0.9871 | 0.9951 | 0.9494 | 0.4850 | 0.7641 |
| transistor | clean | 0.9 | 1 | transistor_best.pt | latent_cos | 0.9142 | 0.9917 | 0.9971 | 0.8973 | 0.9891 | 0.9957 | 0.9516 | 0.4909 | 0.7710 |
| transistor | clean | 0.9 | 1 | transistor_best.pt | latent_cos | 0.9142 | 0.9921 | 0.9967 | 0.8973 | 0.9887 | 0.9951 | 0.9560 | 0.5035 | 0.7859 |
| transistor | multi | 0.2 | 4 | transistor_best.pt | latent_cos | 0.9113 | 0.9921 | 0.9958 | 0.8938 | 0.9889 | 0.9937 | 0.9487 | 0.4821 | 0.7689 |
| transistor | multi | 0.2 | 4 | transistor_best.pt | latent_cos | 0.9113 | 0.9917 | 0.9958 | 0.8938 | 0.9885 | 0.9937 | 0.9497 | 0.4848 | 0.7721 |
| transistor | multi | 0.2 | 4 | transistor_best.pt | latent_cos | 0.9113 | 0.9929 | 0.9958 | 0.8938 | 0.9902 | 0.9937 | 0.9521 | 0.4910 | 0.7796 |
| transistor | multi | 0.2 | 4 | transistor_best.pt | latent_cos | 0.9113 | 0.9929 | 0.9933 | 0.8938 | 0.9895 | 0.9901 | 0.9567 | 0.5040 | 0.7951 |
| transistor | multi | 0.2 | 4 | transistor_best.pt | latent_cos | 0.8862 | 0.8208 | 0.8596 | 0.8754 | 0.7592 | 0.8508 | 0.8332 | 0.3170 | 0.5899 |
| transistor | multi | 0.2 | 4 | transistor_best.pt | latent_cos | 0.8862 | 0.8096 | 0.8558 | 0.8754 | 0.7666 | 0.8472 | 0.8388 | 0.3293 | 0.5959 |
| transistor | multi | 0.2 | 4 | transistor_best.pt | latent_cos | 0.8862 | 0.7963 | 0.8533 | 0.8754 | 0.7759 | 0.8447 | 0.8523 | 0.3600 | 0.6124 |
| transistor | multi | 0.2 | 4 | transistor_best.pt | latent_cos | 0.8862 | 0.7979 | 0.8479 | 0.8754 | 0.8003 | 0.8453 | 0.8842 | 0.4351 | 0.6520 |
| transistor | multi | 0.5 | 4 | transistor_best.pt | latent_cos | 0.9133 | 0.9942 | 0.9975 | 0.8950 | 0.9917 | 0.9964 | 0.9501 | 0.5094 | 0.7951 |
| transistor | multi | 0.5 | 4 | transistor_best.pt | latent_cos | 0.9133 | 0.9937 | 0.9971 | 0.8950 | 0.9910 | 0.9957 | 0.9513 | 0.5128 | 0.7987 |
| transistor | multi | 0.5 | 4 | transistor_best.pt | latent_cos | 0.9133 | 0.9946 | 0.9971 | 0.8950 | 0.9922 | 0.9957 | 0.9538 | 0.5208 | 0.8068 |
| transistor | multi | 0.5 | 4 | transistor_best.pt | latent_cos | 0.9133 | 0.9937 | 0.9971 | 0.8950 | 0.9903 | 0.9958 | 0.9588 | 0.5380 | 0.8222 |
| transistor | multi | 0.5 | 4 | transistor_best.pt | latent_cos | 0.8888 | 0.8621 | 0.8958 | 0.8795 | 0.8188 | 0.8646 | 0.8985 | 0.4201 | 0.7257 |
| transistor | multi | 0.5 | 4 | transistor_best.pt | latent_cos | 0.8888 | 0.8729 | 0.8954 | 0.8795 | 0.8277 | 0.8620 | 0.9033 | 0.4350 | 0.7336 |
| transistor | multi | 0.5 | 4 | transistor_best.pt | latent_cos | 0.8888 | 0.8804 | 0.8992 | 0.8795 | 0.8353 | 0.8649 | 0.9145 | 0.4712 | 0.7539 |
| transistor | multi | 0.5 | 4 | transistor_best.pt | latent_cos | 0.8888 | 0.8804 | 0.9171 | 0.8795 | 0.8248 | 0.8794 | 0.9391 | 0.5526 | 0.7972 |
| transistor | multi | 0.7 | 4 | transistor_best.pt | latent_cos | 0.9158 | 0.9946 | 0.9975 | 0.8979 | 0.9925 | 0.9965 | 0.9519 | 0.5329 | 0.8210 |
| transistor | multi | 0.7 | 4 | transistor_best.pt | latent_cos | 0.9158 | 0.9946 | 0.9975 | 0.8979 | 0.9924 | 0.9965 | 0.9531 | 0.5365 | 0.8247 |
| transistor | multi | 0.7 | 4 | transistor_best.pt | latent_cos | 0.9158 | 0.9933 | 0.9971 | 0.8979 | 0.9904 | 0.9959 | 0.9556 | 0.5451 | 0.8328 |
| transistor | multi | 0.7 | 4 | transistor_best.pt | latent_cos | 0.9158 | 0.9896 | 0.9954 | 0.8979 | 0.9844 | 0.9933 | 0.9608 | 0.5629 | 0.8461 |
| transistor | multi | 0.7 | 4 | transistor_best.pt | latent_cos | 0.8988 | 0.8187 | 0.8808 | 0.8841 | 0.7630 | 0.8486 | 0.9244 | 0.4947 | 0.7878 |
| transistor | multi | 0.7 | 4 | transistor_best.pt | latent_cos | 0.8988 | 0.8263 | 0.8829 | 0.8841 | 0.7740 | 0.8502 | 0.9279 | 0.5112 | 0.7941 |
| transistor | multi | 0.7 | 4 | transistor_best.pt | latent_cos | 0.8988 | 0.8363 | 0.8892 | 0.8841 | 0.7899 | 0.8596 | 0.9359 | 0.5487 | 0.8095 |
| transistor | multi | 0.7 | 4 | transistor_best.pt | latent_cos | 0.8988 | 0.8583 | 0.9154 | 0.8841 | 0.8184 | 0.8873 | 0.9532 | 0.6239 | 0.8411 |
| transistor | multi | 0.9 | 4 | transistor_best.pt | latent_cos | 0.9200 | 0.9883 | 0.9921 | 0.9026 | 0.9845 | 0.9893 | 0.9539 | 0.5724 | 0.8631 |
| transistor | multi | 0.9 | 4 | transistor_best.pt | latent_cos | 0.9200 | 0.9879 | 0.9921 | 0.9026 | 0.9836 | 0.9893 | 0.9552 | 0.5764 | 0.8661 |
| transistor | multi | 0.9 | 4 | transistor_best.pt | latent_cos | 0.9200 | 0.9867 | 0.9921 | 0.9026 | 0.9816 | 0.9890 | 0.9582 | 0.5858 | 0.8720 |
| transistor | multi | 0.9 | 4 | transistor_best.pt | latent_cos | 0.9200 | 0.9800 | 0.9950 | 0.9026 | 0.9688 | 0.9929 | 0.9643 | 0.6047 | 0.8806 |
| transistor | multi | 0.9 | 4 | transistor_best.pt | latent_cos | 0.9017 | 0.7929 | 0.8683 | 0.8894 | 0.7671 | 0.8396 | 0.9321 | 0.5379 | 0.8058 |
| transistor | multi | 0.9 | 4 | transistor_best.pt | latent_cos | 0.9017 | 0.8192 | 0.8746 | 0.8894 | 0.7940 | 0.8444 | 0.9350 | 0.5556 | 0.8119 |
| transistor | multi | 0.9 | 4 | transistor_best.pt | latent_cos | 0.9017 | 0.8375 | 0.8875 | 0.8894 | 0.8142 | 0.8530 | 0.9416 | 0.5920 | 0.8269 |
| transistor | multi | 0.9 | 4 | transistor_best.pt | latent_cos | 0.9017 | 0.8721 | 0.9275 | 0.8894 | 0.8325 | 0.8958 | 0.9569 | 0.6607 | 0.8580 |
| transistor | single | 0.2 | 1 | transistor_best.pt | latent_cos | 0.9092 | 0.9946 | 0.9958 | 0.8922 | 0.9921 | 0.9937 | 0.9484 | 0.4801 | 0.7683 |
| transistor | single | 0.2 | 1 | transistor_best.pt | latent_cos | 0.9092 | 0.9937 | 0.9958 | 0.8922 | 0.9910 | 0.9937 | 0.9494 | 0.4828 | 0.7716 |
| transistor | single | 0.2 | 1 | transistor_best.pt | latent_cos | 0.9092 | 0.9946 | 0.9958 | 0.8922 | 0.9924 | 0.9937 | 0.9518 | 0.4891 | 0.7791 |
| transistor | single | 0.2 | 1 | transistor_best.pt | latent_cos | 0.9092 | 0.9933 | 0.9958 | 0.8922 | 0.9901 | 0.9937 | 0.9564 | 0.5025 | 0.7951 |
| transistor | single | 0.2 | 1 | transistor_best.pt | latent_cos | 0.8796 | 0.7475 | 0.8342 | 0.8699 | 0.6652 | 0.8210 | 0.7700 | 0.1677 | 0.3170 |
| transistor | single | 0.2 | 1 | transistor_best.pt | latent_cos | 0.8796 | 0.7621 | 0.8267 | 0.8699 | 0.7043 | 0.8158 | 0.7728 | 0.1745 | 0.3227 |
| transistor | single | 0.2 | 1 | transistor_best.pt | latent_cos | 0.8796 | 0.7738 | 0.8213 | 0.8699 | 0.7321 | 0.8166 | 0.7796 | 0.1915 | 0.3412 |
| transistor | single | 0.2 | 1 | transistor_best.pt | latent_cos | 0.8796 | 0.7633 | 0.8150 | 0.8699 | 0.7463 | 0.8192 | 0.8081 | 0.2541 | 0.4014 |
| transistor | single | 0.5 | 1 | transistor_best.pt | latent_cos | 0.9150 | 0.9946 | 0.9979 | 0.8962 | 0.9921 | 0.9969 | 0.9497 | 0.5057 | 0.7927 |
| transistor | single | 0.5 | 1 | transistor_best.pt | latent_cos | 0.9150 | 0.9958 | 0.9975 | 0.8962 | 0.9939 | 0.9962 | 0.9509 | 0.5091 | 0.7964 |
| transistor | single | 0.5 | 1 | transistor_best.pt | latent_cos | 0.9150 | 0.9958 | 0.9979 | 0.8962 | 0.9939 | 0.9968 | 0.9534 | 0.5173 | 0.8046 |
| transistor | single | 0.5 | 1 | transistor_best.pt | latent_cos | 0.9150 | 0.9929 | 0.9975 | 0.8962 | 0.9898 | 0.9963 | 0.9585 | 0.5352 | 0.8208 |
| transistor | single | 0.5 | 1 | transistor_best.pt | latent_cos | 0.8825 | 0.7871 | 0.8717 | 0.8609 | 0.7501 | 0.8353 | 0.7852 | 0.3036 | 0.5398 |
| transistor | single | 0.5 | 1 | transistor_best.pt | latent_cos | 0.8825 | 0.8058 | 0.8696 | 0.8609 | 0.7834 | 0.8325 | 0.7930 | 0.3158 | 0.5477 |
| transistor | single | 0.5 | 1 | transistor_best.pt | latent_cos | 0.8825 | 0.8146 | 0.8654 | 0.8609 | 0.7956 | 0.8243 | 0.8125 | 0.3440 | 0.5724 |
| transistor | single | 0.5 | 1 | transistor_best.pt | latent_cos | 0.8825 | 0.8029 | 0.8506 | 0.8609 | 0.7625 | 0.8134 | 0.8615 | 0.4196 | 0.6396 |
| transistor | single | 0.7 | 1 | transistor_best.pt | latent_cos | 0.9150 | 0.9871 | 0.9925 | 0.8963 | 0.9836 | 0.9897 | 0.9508 | 0.5271 | 0.8139 |
| transistor | single | 0.7 | 1 | transistor_best.pt | latent_cos | 0.9150 | 0.9867 | 0.9925 | 0.8963 | 0.9823 | 0.9897 | 0.9521 | 0.5307 | 0.8176 |
| transistor | single | 0.7 | 1 | transistor_best.pt | latent_cos | 0.9150 | 0.9888 | 0.9929 | 0.8963 | 0.9847 | 0.9900 | 0.9548 | 0.5395 | 0.8262 |
| transistor | single | 0.7 | 1 | transistor_best.pt | latent_cos | 0.9150 | 0.9875 | 0.9917 | 0.8963 | 0.9813 | 0.9881 | 0.9601 | 0.5582 | 0.8409 |
| transistor | single | 0.7 | 1 | transistor_best.pt | latent_cos | 0.8954 | 0.7992 | 0.8696 | 0.8742 | 0.7779 | 0.8481 | 0.8427 | 0.4002 | 0.6529 |
| transistor | single | 0.7 | 1 | transistor_best.pt | latent_cos | 0.8954 | 0.8137 | 0.8704 | 0.8742 | 0.7994 | 0.8492 | 0.8499 | 0.4152 | 0.6594 |
| transistor | single | 0.7 | 1 | transistor_best.pt | latent_cos | 0.8954 | 0.8229 | 0.8708 | 0.8742 | 0.8012 | 0.8538 | 0.8678 | 0.4480 | 0.6796 |
| transistor | single | 0.7 | 1 | transistor_best.pt | latent_cos | 0.8954 | 0.8283 | 0.8800 | 0.8742 | 0.7922 | 0.8641 | 0.9072 | 0.5251 | 0.7363 |
| transistor | single | 0.9 | 1 | transistor_best.pt | latent_cos | 0.9213 | 0.9742 | 0.9875 | 0.9063 | 0.9690 | 0.9828 | 0.9516 | 0.5583 | 0.8519 |
| transistor | single | 0.9 | 1 | transistor_best.pt | latent_cos | 0.9213 | 0.9792 | 0.9879 | 0.9063 | 0.9721 | 0.9833 | 0.9531 | 0.5626 | 0.8552 |
| transistor | single | 0.9 | 1 | transistor_best.pt | latent_cos | 0.9213 | 0.9754 | 0.9888 | 0.9063 | 0.9623 | 0.9845 | 0.9564 | 0.5727 | 0.8621 |
| transistor | single | 0.9 | 1 | transistor_best.pt | latent_cos | 0.9213 | 0.9758 | 0.9892 | 0.9063 | 0.9588 | 0.9844 | 0.9632 | 0.5942 | 0.8738 |
| transistor | single | 0.9 | 1 | transistor_best.pt | latent_cos | 0.8967 | 0.7829 | 0.8633 | 0.8851 | 0.7648 | 0.8465 | 0.9140 | 0.5203 | 0.7826 |
| transistor | single | 0.9 | 1 | transistor_best.pt | latent_cos | 0.8967 | 0.8154 | 0.8708 | 0.8851 | 0.8020 | 0.8539 | 0.9184 | 0.5371 | 0.7890 |
| transistor | single | 0.9 | 1 | transistor_best.pt | latent_cos | 0.8967 | 0.8471 | 0.8812 | 0.8851 | 0.8310 | 0.8617 | 0.9282 | 0.5720 | 0.8053 |
| transistor | single | 0.9 | 1 | transistor_best.pt | latent_cos | 0.8967 | 0.8608 | 0.9150 | 0.8851 | 0.8376 | 0.8976 | 0.9488 | 0.6455 | 0.8404 |
