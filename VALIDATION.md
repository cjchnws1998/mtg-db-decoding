# Packaging verification

ICDAR2015 baseline seed42 best checkpoint SHA-256
a18a427f34efd4d5bbed596395f76ae2c3eaf80426ae08f4fc7209b7d0f8be7e.

The packaged code performed new FP32 inference on all 100 validation images.

| Decoder | P (%) | R (%) | H (%) |
| --- | --- | --- | --- |
| B* | 84.4660 | 66.1597 | 74.2004 |
| M+TG mean | 84.6512 | 69.2015 | 76.1506 |

Full/local comparison covered 90 candidate interfaces. Gate mismatches 0,
images with unequal boxes 0, maximum absolute T_mean error
0.00000008940696716308594.

A two-image five-path timing run completed. This smoke run is separate from the
recorded 500-image paper timing results.

AUC recomputation, feature threshold selection, paired nine-model statistics,
standard-head statistics and ablation aggregation completed from packaged CSVs.
Figure source reconstruction completed on seven cases using external images.

The B* P/R/H exactly matches the archived seed42 validation grid at score 0.55 and unclip 1.2.


## External dependency refactor

FPN/ASF/head objects, scoring, training targets and losses now come from the
external pinned checkout. Final 100-image validation preserved the table above.
There were 90 interfaces, zero changed decisions, zero changed output-box sets,
and maximum mean error 0.00000008940696716308594.
PG and TBG each had 67 extra parameters and nonzero alpha gradients in synthetic
backward checks. Four official checkpoint types strictly loaded.
No full training run or new nine-model test study was performed.
