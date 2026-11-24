# H0 on Melanoma: does the GatewayNAS search criterion rank candidates like full training?

Author: Youssouf Keita (M.Tech VLSI Design and Embedded Systems, KIIT). Runs on 24 Nov 2026 (pass 1 and pass 2).

This is hypothesis H0 of my own improvement programme on GatewayNAS (Garavagno et al., IEEE Internet of Things Journal, vol. 12, no. 21, 2025). The status of this study is **preliminary**: one dataset, a test set of 1000 images, one laptop CPU.

## Question

GatewayNAS scores each candidate (k,c) with the maximum validation accuracy over 3 training epochs and keeps the best one. Does this score rank candidates like a full training would? All runs are on a laptop CPU (conda environment `gatewaynas`, TensorFlow 2.15).

## Protocol

- 20 candidates (k,c): 1:0, 2:1, 2:2, 3:1, 3:3, 4:2, 4:4, 5:2, 6:3, 6:5, 7:3, 8:3, 8:5, 9:3, 9:4, 10:4, 11:5, 12:4, 14:5, 16:4. This is a spread chosen by me, not necessarily all inside the real search space (its limits were not checked).
- Search evaluation replayed with the unmodified official code (data loading, `model(k,c)`, `quantize_model` for QAT, `compile_model`): batch 16, learning rate 1e-3, 3 calls of `fit(epochs=1)`, 30% validation. Two repeats per candidate. Melanoma data: 9605 images, 2 classes, 32x32x3; 6724 images for training and 2881 for validation during the search.
- Reference ("truth"): full training of the same official model, float, 100 epochs, batch 128, learning rate 1e-2, Adam, 10% validation (8645 / 960 images, seed 11), horizontal flips and rotations, weights of the best epoch (validation accuracy), accuracy on the test set (1000 images). Weight initialisation is not seeded. Pass 1 gives one training per candidate, pass 2 adds two more: **3 trainings per candidate, 60 in total**.
- Criteria compared by Spearman rank correlation with the final accuracy: the official score (max validation accuracy over 3 epochs), validation accuracy at epoch 3, TSE with E=1 (minus the training loss at epoch 3), TSE with E=3 (minus the sum of the 3 training losses). TSE is the training speed estimation of Ru et al., arXiv 2006.04492.

## Files

- `scripts/h0_run.py`: commands `check`, `run`, `analyze`.
- `scripts/h0_size_analysis.py`: reads the results and computes the subset and partial correlations (model size controlled). It never trains.
- `results/h0_search.jsonl`: the 3 epochs (loss, accuracy, validation loss, validation accuracy) of every search replay.
- `results/h0_train.jsonl` and `results/h0_train_k*_c*_r*.csv`: the 60 final trainings, with per-epoch logs.
- `results/h0_size_analysis.txt`: output of `h0_size_analysis.py`.
- `results/h0_spearman.csv`, `results/run.log` (pass 1), `results/run_pass2.log` (pass 2): analysis output and full logs.

## Results (3 trainings per candidate)

Candidates sorted by mean test accuracy over the 3 trainings. Official is the mean over the two search repeats, TSE loss the mean training loss at epoch 3 over the two repeats, best val and test the means over the 3 trainings (as printed by `analyze`), sd test the standard deviation of the test accuracy across the 3 trainings.

| k | c | params | official | TSE loss | best val | test | sd test |
|---|---|--------|----------|----------|----------|------|---------|
| 6 | 5 | 19037 | 0.873 | 0.2744 | 0.9125 | 0.9183 | 0.0023 |
| 10 | 4 | 33229 | 0.897 | 0.2513 | 0.9177 | 0.9173 | 0.0032 |
| 8 | 5 | 32627 | 0.891 | 0.2692 | 0.9153 | 0.9173 | 0.0025 |
| 14 | 5 | 99139 | 0.887 | 0.2618 | 0.9167 | 0.9167 | 0.0021 |
| 4 | 4 | 5491 | 0.889 | 0.2793 | 0.9135 | 0.9147 | 0.0084 |
| 12 | 4 | 46871 | 0.898 | 0.2472 | 0.9184 | 0.9130 | 0.0072 |
| 6 | 3 | 6823 | 0.886 | 0.2790 | 0.9229 | 0.9127 | 0.0071 |
| 3 | 3 | 1877 | 0.861 | 0.2949 | 0.9122 | 0.9117 | 0.0059 |
| 16 | 4 | 82762 | 0.891 | 0.2476 | 0.9194 | 0.9113 | 0.0074 |
| 7 | 3 | 9221 | 0.893 | 0.2784 | 0.9125 | 0.9110 | 0.0062 |
| 8 | 3 | 11756 | 0.889 | 0.2735 | 0.9198 | 0.9107 | 0.0059 |
| 9 | 4 | 26986 | 0.897 | 0.2503 | 0.9194 | 0.9097 | 0.0051 |
| 11 | 5 | 62798 | 0.865 | 0.2580 | 0.9201 | 0.9090 | 0.0095 |
| 5 | 2 | 2117 | 0.873 | 0.3089 | 0.9097 | 0.9067 | 0.0065 |
| 9 | 3 | 14847 | 0.892 | 0.2756 | 0.9167 | 0.9053 | 0.0038 |
| 4 | 2 | 1406 | 0.877 | 0.3114 | 0.9000 | 0.8977 | 0.0025 |
| 2 | 2 | 416 | 0.857 | 0.3592 | 0.8948 | 0.8940 | 0.0017 |
| 3 | 1 | 302 | 0.810 | 0.3930 | 0.8924 | 0.8837 | 0.0032 |
| 2 | 1 | 166 | 0.816 | 0.4433 | 0.8847 | 0.8810 | 0.0078 |
| 1 | 0 | 36 | 0.770 | 0.5059 | 0.8212 | 0.8323 | 0.0025 |

Spearman rank correlation of each criterion with the final accuracy (20 candidates, means over 3 trainings, output of `python h0_run.py analyze`):

| Criterion | best val (100 ep) | mean val, last 10 ep | test |
|-----------|-------------------|----------------------|------|
| Official score (max val acc, 3 epochs) | 0.646 | 0.523 | 0.551 |
| Validation accuracy at epoch 3 | 0.563 | 0.272 | 0.533 |
| TSE E=1 (minus training loss at epoch 3) | 0.825 | 0.722 | 0.646 |
| TSE E=3 (minus sum of 3 training losses) | 0.807 | 0.731 | 0.652 |

For comparison, pass 1 (one training per candidate) gave against the test accuracy: official 0.565, validation accuracy at epoch 3 0.407, TSE E=1 0.750, TSE E=3 0.761.

Noise:
- Search: the mean standard deviation of the official score between the two repeats of the same candidate is 0.0113 (pass 1: mean absolute difference 0.016, maximum 0.067 for (11,5): 0.831 then 0.898).
- Reference: the mean standard deviation of the test accuracy across the 3 trainings of a candidate is 0.0050 (maximum 0.0095). With 1000 test images, a test difference below 1 point cannot be distinguished.

Size-controlled analysis (`python h0_size_analysis.py`, Spearman with the mean test accuracy):

| Subset | n | official | TSE E=1 | parameters |
|--------|---|----------|---------|------------|
| all candidates | 20 | 0.551 | 0.646 | 0.676 |
| k >= 4 | 15 | 0.157 | 0.324 | 0.406 |
| more than 5000 parameters | 13 | -0.138 | -0.019 | 0.113 |

Partial Spearman correlation with the test accuracy, controlling for log(parameters), 20 candidates: official 0.156, TSE E=1 0.011. TSE E=1 and the number of parameters give almost the same ranking (Spearman 0.95).

First choices: the official score and TSE E=1 both pick (12,4) first (mean test 0.9130). The best mean test accuracy is (6,5) with 0.9183. Among the 15 candidates with k >= 4 the mean test accuracy goes from 0.8977 to 0.9183.

## Reading

- The official criterion separates weak candidates from strong ones, but does not rank the strong ones: its correlation falls from 0.55 on 20 candidates to 0.16 for k >= 4 and -0.14 above 5000 parameters (not distinguishable from 0 with 13 candidates).
- TSE ranks better over the 20 candidates, but this is a model-size effect. Controlling for size, its partial correlation is 0.01. These data give no support to replacing the official criterion by TSE (hypothesis H1).
- The loss of ranking power between strong candidates is partly a limit of the reference itself: the strong candidates are within 2 points of each other and the test noise is 0.5 points.
- Not concluded: one dataset, one search replay pair per candidate, test set of 1000 images. TSE with the exponential moving average of the paper (gamma 0.999) is not implemented, because it needs per-step losses.

## Technical findings along the way

- The official model `model(k,c)[0]` is not the architecture as written in the paper text: it has BatchNorm and ReLU after the first convolution and no min-max rescaling inside the model. With (9,4) it has 26986 parameters, against 26950 for a model built from the paper text. The effect on accuracy is not measured.
- In the official code, the final training is float followed by full-integer post-training quantization, while the search uses quantization-aware training (the QAT line is commented out in `train_resulting_architecture_process`).
- Saving then reloading the best `.keras` checkpoint hung forever with this model; the script keeps the best weights in memory instead.
- One search replay takes about 30 to 50 seconds per candidate on this laptop; pass 2 (40 trainings) took 58 minutes, 2.9 minutes per training on average.

## Next steps

1. Repeat on another dataset (CIFAR-10 or Visual Wake Words), then confirm on the Raspberry Pi.
2. Keep the TSE question open: test it where size does not dominate (candidates of equal parameter count), or with the per-step TSE of the paper.
3. Look at hypothesis H2 (patience in the greedy search): the search noise of 1 to 1.6 points on the score is of the size of the differences the strict ">" comparison reacts to.

## Reproducibility

- Pass 1 script: `scripts/h0_run.py`, identical to `scripts/archive/h0_run_pass1.py` (sha256 `b3ef0cf29478ff3b25e10720621d53150e49a64102586127f29786f3b892a08a`). Pass 2 ran the same script with `--train-reps 3`; it adds only trainings (repeats 1 and 2) to the same result files. `scripts/archive/h0_run_v1_not_used.py` is an earlier version that produced no result.
- `scripts/GatewayNAS_official_copy.py` is an unmodified copy of the official code (sha256 `efa333f2c37144d5450719c14d3e39772a77112a8bda0e382bba4d2c9671119c`), CC-BY 4.0, source https://github.com/AndreaMattiaGaravagno/GatewayNAS.
- Datasets are not included: the paths are read from the Melanoma search script of this repository.
- Environment: `results/environment_pass1.txt` (conda environment `gatewaynas`, TensorFlow 2.15, CPU only).
- Commands: `conda activate gatewaynas`, then from `scripts`: `python h0_run.py check`, `python h0_run.py run --train-reps 3`, `python h0_run.py analyze`, `python h0_size_analysis.py`.
- Git tags: `h0-pass1` (pass 1), `h0-pass2` (pass 1 and pass 2).
