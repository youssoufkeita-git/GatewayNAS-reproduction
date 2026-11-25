# H0 on CWRU: does the search criterion rank candidates like full training?

Status: preliminary result, one dataset (CWRU), 3 repeats per candidate. This is a diagnostic, not an improvement of GatewayNAS.

This document is the CWRU counterpart of the Melanoma study (tags `h0-pass1` and `h0-pass2`). The question is the same: does the criterion used by GatewayNAS to rank candidate architectures (k, c) agree with the ranking obtained after full training?

## Setup

- Search configuration: Run 6 of the reproduction (`scripts/GatewayNAS_cwru_run6_config.py`, identical to the file used for the Run 6 search, sha256 `1664ed0e3c33a44f748ac947a8b40198c360d7e03dc968d2e46b65efb413216c`). Search of 50 epochs per candidate, QAT, batch 16, learning rate 1e-3, score = best validation accuracy.
- Data: CWRU, normalized to [0, 1]. Train 950 samples, test 240 samples, 10 classes, input shape (1, 512, 1). Search split: 30% of train (665 / 285, seed 42). Final split: 10% (855 / 95, seed 43).
- Candidates: 20 architectures (k:c) = 1:1, 2:2, 2:4, 2:6, 3:3, 3:5, 4:3, 4:4, 4:6, 5:4, 6:3, 6:4, 6:6, 7:5, 8:4, 8:6, 9:5, 10:4, 12:5, 14:4.
- Repeats: 3 search runs and 3 final trainings per candidate (60 searches, 60 trainings, 0 failures).
- Final training (reference truth): float, 500 epochs, batch 128, learning rate 1e-2, best validation accuracy kept (strict improvement), then official full-integer post-training quantization.
- Three reference truths on the 240-sample test set: float accuracy, int8 accuracy with the official truncating conversion (`trunc`), int8 accuracy with rounding (`round`). The test set is the reference truth only. It is never used as a selection criterion.
- Criteria compared: the official score (maximum validation accuracy) at epoch 3 and at epoch 50, validation accuracy at the last epoch, TSE E=1 (minus the training loss at the last epoch of the budget), TSE E=3 (minus the sum of the last 3 training losses), and the number of parameters as a reference.

## Results

Means over repeats, sorted by float test accuracy.

| k | c | params | off3 | off50 | best val | float | int8 trunc | int8 round | sd float |
|---|---|-------:|-----:|------:|---------:|------:|-----------:|-----------:|---------:|
| 5 | 4 | 3309 | 0.101 | 0.799 | 0.9965 | 0.9958 | 0.8028 | 0.9431 | 0.0042 |
| 7 | 5 | 9483 | 0.117 | 0.990 | 1.0000 | 0.9958 | 0.8472 | 0.9417 | 0.0000 |
| 10 | 4 | 11897 | 0.108 | 0.924 | 1.0000 | 0.9931 | 0.8458 | 0.8958 | 0.0087 |
| 12 | 5 | 25327 | 0.103 | 0.998 | 1.0000 | 0.9917 | 0.7958 | 0.9153 | 0.0042 |
| 6 | 3 | 2659 | 0.104 | 0.687 | 1.0000 | 0.9917 | 0.8847 | 0.9417 | 0.0042 |
| 6 | 4 | 4613 | 0.128 | 0.846 | 1.0000 | 0.9903 | 0.8125 | 0.8917 | 0.0134 |
| 4 | 4 | 2161 | 0.111 | 0.703 | 1.0000 | 0.9861 | 0.8306 | 0.9375 | 0.0127 |
| 3 | 3 | 829 | 0.108 | 0.735 | 0.9930 | 0.9833 | 0.9278 | 0.9556 | 0.0125 |
| 9 | 5 | 14892 | 0.114 | 0.999 | 1.0000 | 0.9819 | 0.8542 | 0.9681 | 0.0127 |
| 4 | 3 | 1291 | 0.102 | 0.677 | 0.9895 | 0.9806 | 0.8833 | 0.9333 | 0.0048 |
| 14 | 4 | 22559 | 0.118 | 0.995 | 1.0000 | 0.9792 | 0.9306 | 0.9833 | 0.0110 |
| 6 | 6 | 9548 | 0.105 | 0.973 | 0.9965 | 0.9764 | 0.8611 | 0.9514 | 0.0229 |
| 3 | 5 | 2138 | 0.104 | 0.821 | 0.9965 | 0.9764 | 0.7819 | 0.9611 | 0.0134 |
| 8 | 4 | 7690 | 0.107 | 0.946 | 1.0000 | 0.9750 | 0.7681 | 0.8722 | 0.0220 |
| 2 | 4 | 707 | 0.101 | 0.866 | 0.9965 | 0.9681 | 0.8097 | 0.9458 | 0.0307 |
| 4 | 6 | 4495 | 0.102 | 0.916 | 0.9965 | 0.9653 | 0.7458 | 0.9611 | 0.0210 |
| 8 | 6 | 16223 | 0.107 | 0.992 | 1.0000 | 0.9653 | 0.7764 | 0.9069 | 0.0301 |
| 2 | 6 | 1432 | 0.104 | 0.849 | 1.0000 | 0.9417 | 0.7278 | 0.8750 | 0.0072 |
| 2 | 2 | 232 | 0.102 | 0.577 | 0.6351 | 0.6736 | 0.5319 | 0.6903 | 0.1275 |
| 1 | 1 | 54 | 0.102 | 0.372 | 0.7123 | 0.6639 | 0.4875 | 0.5931 | 0.0048 |

Spearman rank correlation between each criterion and the final accuracy (20 candidates).

| Criterion | best val (95) | mean val last 10 ep | test float (240) | test int8 trunc | test int8 round |
|---|---:|---:|---:|---:|---:|
| official score, 3 epochs | 0.651 | 0.100 | 0.338 | 0.454 | 0.107 |
| val acc epoch 3 | 0.182 | 0.262 | 0.093 | 0.399 | 0.154 |
| TSE E=1, epoch 3 | 0.729 | 0.729 | 0.475 | 0.311 | 0.256 |
| TSE E=3, epoch 3 | 0.716 | 0.738 | 0.455 | 0.320 | 0.281 |
| official score, 50 epochs | 0.628 | 0.794 | 0.174 | 0.180 | 0.369 |
| val acc epoch 50 | 0.664 | 0.812 | 0.147 | 0.104 | 0.269 |
| TSE E=1, epoch 50 | 0.658 | 0.788 | 0.370 | 0.278 | 0.296 |
| TSE E=3, epoch 50 | 0.658 | 0.788 | 0.370 | 0.278 | 0.296 |
| number of parameters | 0.718 | 0.762 | 0.404 | 0.292 | 0.265 |

Noise between repeats of the same (k, c):

- official score at 3 epochs: mean std 0.0092
- official score at 50 epochs: mean std 0.0592
- float test accuracy of the final trainings: mean std 0.0184 (about 4 test samples out of 240)

Derived from the table of means above (not produced by `h0_run_cwru.py analyze`):

- Mean over the 20 candidates: float 0.949, int8 trunc 0.795, int8 round 0.903.
- Excluding the two failing candidates (1:1 and 2:2), the mean over the 18 others is float 0.980, int8 trunc 0.827, int8 round 0.932. The difference round minus trunc is +0.105 on average.
- On these 18 candidates, 17 have a float accuracy within two standard deviations (0.0184) of the best one.
- On these 18 candidates, Spearman of the official score at 50 epochs against float / trunc / round: -0.129 / -0.125 / 0.121. At 3 epochs: 0.244 / 0.385 / -0.017. Number of parameters: 0.189 / 0.028 / -0.014.

## Reading

1. The 3-epoch criterion is blind on CWRU. All official scores at 3 epochs are between 0.101 and 0.128, which is chance level for 10 classes. The ranking it produces is dominated by noise.
2. At 50 epochs, the official score does separate the two failing candidates. 1:1 (0.372) and 2:2 (0.577) have the two lowest scores and the two lowest float accuracies (0.664 and 0.674, against 0.942 to 0.996 for all the others).
3. Among the 18 working candidates, the criterion carries no usable ranking information. The correlations with float and int8 accuracy are close to zero, and the float truth is at ceiling: 17 of 18 candidates are within two standard deviations of the best.
4. The search score itself is very noisy at 50 epochs (mean std 0.059 between repeats of the same candidate), larger than the spread of the accuracies it is supposed to rank.
5. TSE does not bring a clear gain. TSE E=1 at 3 epochs is higher than the official score against float (0.475 against 0.338) but lower against int8 trunc (0.311 against 0.454). At 50 epochs it is higher against float (0.370 against 0.174) and lower against int8 round (0.296 against 0.369). As on Melanoma, the TSE and the parameter count carry a similar signal (0.404 for the parameter count against float).
6. The int8 accuracy depends strongly on the evaluation routine. The same quantized models score 0.795 on average with the official truncating conversion and 0.903 with rounding. The mechanism is not verified.

Conclusion: H1 (replace the official criterion by TSE) is not supported on CWRU either. The criterion separates weak candidates from working ones but does not rank the working ones. The difference between the truncating and the rounding evaluation is a separate lead, to be tested alone.

## Limits

- One dataset, 3 repeats per candidate, 20 candidates. Preliminary.
- Test set of 240 samples: about 1.9 points of noise at 90% accuracy. Final validation set of 95 samples.
- Float truth at ceiling: many ties and differences within the noise of the final trainings (mean std 0.0184).
- The int8 truths are noisier than the float truth. The 240-sample test set is shared by all three truths.
- The 3-epoch criterion is blind by construction on this dataset (validation accuracy stays at chance until about epoch 10), so its Spearman values are not evidence for or against the criterion in general.
- The numbers in the section "Derived from the table of means" were computed from the table, not by the repository script.

## Reproducibility

- Script: `scripts/h0_run_cwru.py` (committed before the run, commit `bb63aeb`). Search configuration: `scripts/GatewayNAS_cwru_run6_config.py`.
- Raw results: `results/cwru/h0_search.jsonl` (60 searches, all 50 epochs recorded), `results/cwru/h0_train.jsonl` (60 trainings), `results/cwru/h0_train_k*_c*_r*.csv` (500 epochs each), `results/cwru/analysis.txt`, `results/cwru/h0_spearman.csv`, `results/cwru/run.log`.
- Full run: about 2 h 30 min on one machine, 0 failures. The complete raw log is kept outside the repository.
- Re-run the analysis only: `python h0_run_cwru.py analyze` from the `scripts` folder.
- Tag: `h0-cwru-pass1`.

## Next steps

- H2: patience in the greedy search.
- H3: consistent QAT, and a controlled test of the truncating versus the rounding conversion, one change per experiment.
- A second dataset for H0, with a larger test set.
