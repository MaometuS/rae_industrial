# RAE-DiT IAD results (J5_grid32_lr1e5)

Aggregate = mean over categories (ckpt = best / last). Image AUROC/AP reported
for all three aggregations (mean / max / top-1% pixel scores).

## Aggregate

| mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single | 1.0 | 1 | best | dec_diff | 0.7061 | 0.6986 | 0.7521 | 0.7444 | 0.7300 | 0.8009 | 0.6205 | 0.1415 | 0.5085 |
| single | 1.0 | 1 | best | disc | 0.8841 | 0.9607 | 0.9642 | 0.9090 | 0.9665 | 0.9692 | 0.8561 | 0.4935 | 0.7397 |
| single | 1.0 | 1 | best | disc+gf | 0.8823 | 0.9618 | 0.9607 | 0.9074 | 0.9694 | 0.9661 | 0.8754 | 0.5236 | 0.7652 |
| single | 1.0 | 1 | best | fuse_disc | 0.8778 | 0.9238 | 0.9451 | 0.8925 | 0.9424 | 0.9607 | 0.8165 | 0.3068 | 0.6512 |
| single | 1.0 | 1 | best | fuse_disc+gf | 0.8764 | 0.9325 | 0.9415 | 0.8910 | 0.9457 | 0.9578 | 0.8480 | 0.3404 | 0.7261 |
| single | 1.0 | 1 | best | latent_cos | 0.9139 | 0.9240 | 0.9439 | 0.9374 | 0.9299 | 0.9581 | 0.9016 | 0.3873 | 0.7724 |
| single | 1.0 | 1 | best | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9990 | 0.9750 | 0.9813 |
| single | 1.0 | 1 | best | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9997 | 0.9910 | 0.9929 |

## Per-category

| cat | mode | t | reps | ckpt | score | img_auroc_mean | img_auroc_max | img_auroc_top1 | img_ap_mean | img_ap_max | img_ap_top1 | px_auroc | px_ap | aupro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cable | single | 1.0 | 1 | cable_best.pt | latent_cos | 0.8632 | 0.9052 | 0.9172 | 0.9264 | 0.9554 | 0.9628 | 0.9226 | 0.4105 | 0.8510 |
| cable | single | 1.0 | 1 | cable_best.pt | latent_cos | 0.8632 | 0.9084 | 0.9189 | 0.9264 | 0.9574 | 0.9635 | 0.9231 | 0.4099 | 0.8547 |
| cable | single | 1.0 | 1 | cable_best.pt | latent_cos | 0.8632 | 0.9129 | 0.9198 | 0.9264 | 0.9601 | 0.9638 | 0.9241 | 0.4080 | 0.8572 |
| cable | single | 1.0 | 1 | cable_best.pt | latent_cos | 0.8632 | 0.9181 | 0.9217 | 0.9264 | 0.9629 | 0.9646 | 0.9262 | 0.3986 | 0.8588 |
| cable | single | 1.0 | 1 | cable_best.pt | latent_cos | 0.8632 | 0.9260 | 0.9254 | 0.9264 | 0.9660 | 0.9660 | 0.9271 | 0.3644 | 0.8506 |
| cable | single | 1.0 | 1 | cable_best.pt | disc | 0.8690 | 0.9507 | 0.9578 | 0.9270 | 0.9717 | 0.9758 | 0.9244 | 0.5617 | 0.8309 |
| cable | single | 1.0 | 1 | cable_best.pt | disc | 0.8690 | 0.9516 | 0.9575 | 0.9270 | 0.9721 | 0.9756 | 0.9251 | 0.5633 | 0.8322 |
| cable | single | 1.0 | 1 | cable_best.pt | disc | 0.8690 | 0.9513 | 0.9569 | 0.9270 | 0.9720 | 0.9753 | 0.9266 | 0.5670 | 0.8352 |
| cable | single | 1.0 | 1 | cable_best.pt | disc | 0.8690 | 0.9505 | 0.9563 | 0.9270 | 0.9720 | 0.9751 | 0.9305 | 0.5755 | 0.8429 |
| cable | single | 1.0 | 1 | cable_best.pt | disc | 0.8690 | 0.9501 | 0.9573 | 0.9270 | 0.9718 | 0.9755 | 0.9371 | 0.5841 | 0.8518 |
| cable | single | 1.0 | 1 | cable_best.pt | dec_diff | 0.6940 | 0.6201 | 0.6745 | 0.8034 | 0.7424 | 0.7949 | 0.4809 | 0.0813 | 0.4238 |
| cable | single | 1.0 | 1 | cable_best.pt | dec_diff | 0.6940 | 0.6387 | 0.6792 | 0.8034 | 0.7601 | 0.7948 | 0.5000 | 0.0999 | 0.4713 |
| cable | single | 1.0 | 1 | cable_best.pt | dec_diff | 0.6940 | 0.6617 | 0.6745 | 0.8034 | 0.7699 | 0.7882 | 0.5202 | 0.1171 | 0.5131 |
| cable | single | 1.0 | 1 | cable_best.pt | dec_diff | 0.6940 | 0.6630 | 0.6707 | 0.8034 | 0.7758 | 0.7836 | 0.5503 | 0.1356 | 0.5577 |
| cable | single | 1.0 | 1 | cable_best.pt | dec_diff | 0.6940 | 0.6550 | 0.6672 | 0.8034 | 0.7752 | 0.7861 | 0.5882 | 0.1508 | 0.5959 |
| cable | single | 1.0 | 1 | cable_best.pt | fuse_disc | 0.8759 | 0.8495 | 0.9144 | 0.9310 | 0.9088 | 0.9480 | 0.7826 | 0.2164 | 0.5266 |
| cable | single | 1.0 | 1 | cable_best.pt | fuse_disc | 0.8759 | 0.8759 | 0.9142 | 0.9310 | 0.9246 | 0.9478 | 0.7967 | 0.2377 | 0.6069 |
| cable | single | 1.0 | 1 | cable_best.pt | fuse_disc | 0.8759 | 0.8885 | 0.9121 | 0.9310 | 0.9293 | 0.9460 | 0.8098 | 0.2542 | 0.6818 |
| cable | single | 1.0 | 1 | cable_best.pt | fuse_disc | 0.8759 | 0.8996 | 0.9054 | 0.9310 | 0.9339 | 0.9405 | 0.8332 | 0.2708 | 0.7576 |
| cable | single | 1.0 | 1 | cable_best.pt | fuse_disc | 0.8759 | 0.8947 | 0.8967 | 0.9310 | 0.9315 | 0.9344 | 0.8703 | 0.2788 | 0.7928 |
| cable | single | 1.0 | 1 | cable_best.pt | disc+gf | 0.8688 | 0.9477 | 0.9537 | 0.9267 | 0.9706 | 0.9737 | 0.9346 | 0.5988 | 0.8499 |
| cable | single | 1.0 | 1 | cable_best.pt | disc+gf | 0.8688 | 0.9490 | 0.9541 | 0.9267 | 0.9715 | 0.9739 | 0.9348 | 0.5979 | 0.8511 |
| cable | single | 1.0 | 1 | cable_best.pt | disc+gf | 0.8688 | 0.9490 | 0.9546 | 0.9267 | 0.9715 | 0.9742 | 0.9353 | 0.5961 | 0.8522 |
| cable | single | 1.0 | 1 | cable_best.pt | disc+gf | 0.8688 | 0.9485 | 0.9546 | 0.9267 | 0.9713 | 0.9742 | 0.9366 | 0.5934 | 0.8533 |
| cable | single | 1.0 | 1 | cable_best.pt | disc+gf | 0.8688 | 0.9509 | 0.9535 | 0.9267 | 0.9723 | 0.9736 | 0.9397 | 0.5895 | 0.8533 |
| cable | single | 1.0 | 1 | cable_best.pt | fuse_disc+gf | 0.8757 | 0.9089 | 0.9108 | 0.9310 | 0.9439 | 0.9447 | 0.8331 | 0.2643 | 0.7330 |
| cable | single | 1.0 | 1 | cable_best.pt | fuse_disc+gf | 0.8757 | 0.9117 | 0.9095 | 0.9310 | 0.9452 | 0.9435 | 0.8351 | 0.2661 | 0.7487 |
| cable | single | 1.0 | 1 | cable_best.pt | fuse_disc+gf | 0.8757 | 0.9085 | 0.9078 | 0.9310 | 0.9431 | 0.9422 | 0.8393 | 0.2676 | 0.7661 |
| cable | single | 1.0 | 1 | cable_best.pt | fuse_disc+gf | 0.8757 | 0.9022 | 0.9050 | 0.9310 | 0.9385 | 0.9404 | 0.8507 | 0.2698 | 0.7796 |
| cable | single | 1.0 | 1 | cable_best.pt | fuse_disc+gf | 0.8757 | 0.8979 | 0.9003 | 0.9310 | 0.9353 | 0.9375 | 0.8765 | 0.2702 | 0.7935 |
| cable | single | 1.0 | 1 | cable_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9988 | 0.9641 | 0.9773 |
| cable | single | 1.0 | 1 | cable_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9988 | 0.9640 | 0.9771 |
| cable | single | 1.0 | 1 | cable_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9987 | 0.9635 | 0.9767 |
| cable | single | 1.0 | 1 | cable_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9986 | 0.9612 | 0.9745 |
| cable | single | 1.0 | 1 | cable_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9981 | 0.9469 | 0.9654 |
| cable | single | 1.0 | 1 | cable_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9997 | 0.9912 | 0.9940 |
| cable | single | 1.0 | 1 | cable_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9997 | 0.9910 | 0.9938 |
| cable | single | 1.0 | 1 | cable_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9997 | 0.9901 | 0.9929 |
| cable | single | 1.0 | 1 | cable_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9995 | 0.9854 | 0.9892 |
| cable | single | 1.0 | 1 | cable_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9988 | 0.9670 | 0.9766 |
| transistor | single | 1.0 | 1 | transistor_best.pt | latent_cos | 0.9646 | 0.9158 | 0.9646 | 0.9484 | 0.8699 | 0.9488 | 0.8660 | 0.3660 | 0.6781 |
| transistor | single | 1.0 | 1 | transistor_best.pt | latent_cos | 0.9646 | 0.9225 | 0.9650 | 0.9484 | 0.8791 | 0.9491 | 0.8680 | 0.3680 | 0.6799 |
| transistor | single | 1.0 | 1 | transistor_best.pt | latent_cos | 0.9646 | 0.9288 | 0.9654 | 0.9484 | 0.8876 | 0.9499 | 0.8724 | 0.3727 | 0.6840 |
| transistor | single | 1.0 | 1 | transistor_best.pt | latent_cos | 0.9646 | 0.9396 | 0.9683 | 0.9484 | 0.9120 | 0.9540 | 0.8837 | 0.3828 | 0.6945 |
| transistor | single | 1.0 | 1 | transistor_best.pt | latent_cos | 0.9646 | 0.9633 | 0.9729 | 0.9484 | 0.9482 | 0.9585 | 0.9027 | 0.3918 | 0.7154 |
| transistor | single | 1.0 | 1 | transistor_best.pt | disc | 0.8992 | 0.9704 | 0.9742 | 0.8910 | 0.9616 | 0.9668 | 0.7654 | 0.3980 | 0.6213 |
| transistor | single | 1.0 | 1 | transistor_best.pt | disc | 0.8992 | 0.9700 | 0.9737 | 0.8910 | 0.9603 | 0.9663 | 0.7673 | 0.4001 | 0.6235 |
| transistor | single | 1.0 | 1 | transistor_best.pt | disc | 0.8992 | 0.9729 | 0.9737 | 0.8910 | 0.9644 | 0.9660 | 0.7724 | 0.4057 | 0.6296 |
| transistor | single | 1.0 | 1 | transistor_best.pt | disc | 0.8992 | 0.9717 | 0.9708 | 0.8910 | 0.9620 | 0.9615 | 0.7879 | 0.4222 | 0.6475 |
| transistor | single | 1.0 | 1 | transistor_best.pt | disc | 0.8992 | 0.9675 | 0.9642 | 0.8910 | 0.9567 | 0.9537 | 0.8241 | 0.4580 | 0.6825 |
| transistor | single | 1.0 | 1 | transistor_best.pt | dec_diff | 0.7183 | 0.7238 | 0.8608 | 0.6853 | 0.6571 | 0.8342 | 0.6692 | 0.1192 | 0.4354 |
| transistor | single | 1.0 | 1 | transistor_best.pt | dec_diff | 0.7183 | 0.7429 | 0.8329 | 0.6853 | 0.6638 | 0.8129 | 0.6880 | 0.1374 | 0.4763 |
| transistor | single | 1.0 | 1 | transistor_best.pt | dec_diff | 0.7183 | 0.7392 | 0.8129 | 0.6853 | 0.6765 | 0.7965 | 0.7054 | 0.1565 | 0.5083 |
| transistor | single | 1.0 | 1 | transistor_best.pt | dec_diff | 0.7183 | 0.7492 | 0.8117 | 0.6853 | 0.7091 | 0.7998 | 0.7339 | 0.1861 | 0.5437 |
| transistor | single | 1.0 | 1 | transistor_best.pt | dec_diff | 0.7183 | 0.7929 | 0.8371 | 0.6853 | 0.7706 | 0.8181 | 0.7693 | 0.2314 | 0.5592 |
| transistor | single | 1.0 | 1 | transistor_best.pt | fuse_disc | 0.8796 | 0.9579 | 0.9850 | 0.8541 | 0.9468 | 0.9799 | 0.7819 | 0.3042 | 0.5423 |
| transistor | single | 1.0 | 1 | transistor_best.pt | fuse_disc | 0.8796 | 0.9633 | 0.9838 | 0.8541 | 0.9531 | 0.9796 | 0.7945 | 0.3330 | 0.6046 |
| transistor | single | 1.0 | 1 | transistor_best.pt | fuse_disc | 0.8796 | 0.9625 | 0.9783 | 0.8541 | 0.9556 | 0.9747 | 0.8062 | 0.3563 | 0.6398 |
| transistor | single | 1.0 | 1 | transistor_best.pt | fuse_disc | 0.8796 | 0.9692 | 0.9788 | 0.8541 | 0.9642 | 0.9758 | 0.8279 | 0.3878 | 0.6600 |
| transistor | single | 1.0 | 1 | transistor_best.pt | fuse_disc | 0.8796 | 0.9767 | 0.9825 | 0.8541 | 0.9764 | 0.9800 | 0.8619 | 0.4288 | 0.6997 |
| transistor | single | 1.0 | 1 | transistor_best.pt | disc+gf | 0.8958 | 0.9871 | 0.9704 | 0.8882 | 0.9842 | 0.9619 | 0.8036 | 0.4427 | 0.6704 |
| transistor | single | 1.0 | 1 | transistor_best.pt | disc+gf | 0.8958 | 0.9800 | 0.9708 | 0.8882 | 0.9757 | 0.9623 | 0.8049 | 0.4438 | 0.6715 |
| transistor | single | 1.0 | 1 | transistor_best.pt | disc+gf | 0.8958 | 0.9754 | 0.9700 | 0.8882 | 0.9685 | 0.9612 | 0.8078 | 0.4461 | 0.6735 |
| transistor | single | 1.0 | 1 | transistor_best.pt | disc+gf | 0.8958 | 0.9696 | 0.9663 | 0.8882 | 0.9589 | 0.9568 | 0.8167 | 0.4536 | 0.6797 |
| transistor | single | 1.0 | 1 | transistor_best.pt | disc+gf | 0.8958 | 0.9608 | 0.9587 | 0.8882 | 0.9497 | 0.9491 | 0.8405 | 0.4739 | 0.6975 |
| transistor | single | 1.0 | 1 | transistor_best.pt | fuse_disc+gf | 0.8771 | 0.9496 | 0.9738 | 0.8509 | 0.9286 | 0.9710 | 0.8377 | 0.3989 | 0.6734 |
| transistor | single | 1.0 | 1 | transistor_best.pt | fuse_disc+gf | 0.8771 | 0.9483 | 0.9746 | 0.8509 | 0.9357 | 0.9718 | 0.8395 | 0.4021 | 0.6782 |
| transistor | single | 1.0 | 1 | transistor_best.pt | fuse_disc+gf | 0.8771 | 0.9542 | 0.9758 | 0.8509 | 0.9469 | 0.9731 | 0.8429 | 0.4068 | 0.6832 |
| transistor | single | 1.0 | 1 | transistor_best.pt | fuse_disc+gf | 0.8771 | 0.9679 | 0.9783 | 0.8509 | 0.9642 | 0.9761 | 0.8523 | 0.4180 | 0.6920 |
| transistor | single | 1.0 | 1 | transistor_best.pt | fuse_disc+gf | 0.8771 | 0.9762 | 0.9796 | 0.8509 | 0.9752 | 0.9773 | 0.8725 | 0.4399 | 0.7132 |
| transistor | single | 1.0 | 1 | transistor_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9996 | 0.9916 | 0.9906 |
| transistor | single | 1.0 | 1 | transistor_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9996 | 0.9915 | 0.9905 |
| transistor | single | 1.0 | 1 | transistor_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9995 | 0.9914 | 0.9902 |
| transistor | single | 1.0 | 1 | transistor_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9995 | 0.9905 | 0.9888 |
| transistor | single | 1.0 | 1 | transistor_best.pt | oracle16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9992 | 0.9854 | 0.9819 |
| transistor | single | 1.0 | 1 | transistor_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9999 | 0.9987 | 0.9986 |
| transistor | single | 1.0 | 1 | transistor_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9999 | 0.9986 | 0.9986 |
| transistor | single | 1.0 | 1 | transistor_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9999 | 0.9985 | 0.9983 |
| transistor | single | 1.0 | 1 | transistor_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9999 | 0.9976 | 0.9971 |
| transistor | single | 1.0 | 1 | transistor_best.pt | oracle32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9996 | 0.9921 | 0.9901 |
