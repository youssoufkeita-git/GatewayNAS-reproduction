# H0 on Melanoma: does the GatewayNAS search criterion rank candidates like full training? (pass 1)

Author: Youssouf Keita (M.Tech VLSI Design and Embedded Systems, KIIT). Run on 24 Nov 2026.

This is hypothesis H0 of my own improvement programme on GatewayNAS (Garavagno et al., IEEE Internet of Things Journal, vol. 12, no. 21, 2025). The status of this study is **preliminary**: one dataset, one final training per candidate, a test set of 1000 images.

## Question

GatewayNAS scores each candidate (k,c) with the maximum validation accuracy over 3 training epochs and keeps the best one. Does this score rank candidates like a full training would? All runs are on a laptop CPU (conda environment `gatewaynas`, TensorFlow 2.15).

## Protocol

- 20 candidates (k,c): 1:0, 2:1, 2:2, 3:1, 3:3, 4:2, 4:4, 5:2, 6:3, 6:5, 7:3, 8:3, 8:5, 9:3, 9:4, 10:4, 11:5, 12:4, 14:5, 16:4. This is a spread chosen by me, not necessarily all inside the real search space (its limits were not checked).
- Search evaluation replayed with the unmodified official code (data loading, `model(k,c)`, `quantize_model` for QAT, `compile_model`): batch 16, learning rate 1e-3, 3 calls of `fit(epochs=1)`, 30% validation. Two repeats per candidate. Melanoma data: 9605 images, 2 classes, 32x32x3; 6724 images for training and 2881 for validation during the search.
- Reference ("truth"): full training of the same official model, float, 100 epochs, batch 128, learning rate 1e-2, Adam, 10% validation (8645 / 960 images, seed 11), horizontal flips and rotations, weights of the best epoch (validation accuracy), accuracy on the test set (1000 images). One training per candidate.
- Criteria compared by Spearman rank correlation with the final accuracy: the official score (max validation accuracy over 3 epochs), validation accuracy at epoch 3, TSE with E=1 (minus the training loss at epoch 3), TSE with E=3 (minus the sum of the 3 training losses). TSE is the training speed estimation of Ru et al., arXiv 2006.04492.

## Files

- `scripts/h0_run.py`: commands `check`, `run`, `analyze`.
- `results/h0_search.jsonl`: the 3 epochs (loss, accuracy, validation loss, validation accuracy) of every search replay.
- `results/h0_train.jsonl` and `results/h0_train_k*_c*_r0.csv`: final trainings, with per-epoch logs.
- `results/h0_spearman.csv`, `results/run.log`: analysis output and full log.

## Results

Candidates sorted by test accuracy. Score r0 and r1 are the official score of the two search repeats. TSE loss is the mean over the two repeats of the training loss at epoch 3. Best val is the best validation accuracy over 100 epochs, last10 the mean validation accuracy of the last 10 epochs.

| k | c | params | score r0 | score r1 | TSE loss | best val | last10 | test |
|---|---|--------|----------|----------|----------|----------|--------|------|
| 6 | 5 | 19037 | 0.874 | 0.873 | 0.2744 | 0.9156 | 0.8773 | 0.921 |
| 10 | 4 | 33229 | 0.897 | 0.897 | 0.2513 | 0.9156 | 0.8830 | 0.921 |
| 8 | 5 | 32627 | 0.893 | 0.888 | 0.2692 | 0.9187 | 0.8927 | 0.920 |
| 12 | 4 | 46871 | 0.898 | 0.898 | 0.2472 | 0.9198 | 0.8980 | 0.919 |
| 4 | 4 | 5491 | 0.888 | 0.889 | 0.2793 | 0.9167 | 0.9049 | 0.919 |
| 11 | 5 | 62798 | 0.831 | 0.898 | 0.2580 | 0.9281 | 0.9053 | 0.918 |
| 14 | 5 | 99139 | 0.884 | 0.890 | 0.2618 | 0.9208 | 0.8938 | 0.916 |
| 8 | 3 | 11756 | 0.896 | 0.883 | 0.2735 | 0.9156 | 0.8628 | 0.915 |
| 16 | 4 | 82762 | 0.896 | 0.887 | 0.2476 | 0.9177 | 0.8924 | 0.914 |
| 5 | 2 | 2117 | 0.864 | 0.882 | 0.3089 | 0.9052 | 0.8563 | 0.913 |
| 9 | 4 | 26986 | 0.896 | 0.899 | 0.2503 | 0.9198 | 0.8654 | 0.911 |
| 7 | 3 | 9221 | 0.898 | 0.888 | 0.2784 | 0.9073 | 0.8904 | 0.906 |
| 3 | 3 | 1877 | 0.853 | 0.869 | 0.2949 | 0.9125 | 0.8661 | 0.905 |
| 6 | 3 | 6823 | 0.880 | 0.892 | 0.2790 | 0.9229 | 0.8868 | 0.905 |
| 9 | 3 | 14847 | 0.890 | 0.894 | 0.2756 | 0.9167 | 0.8776 | 0.901 |
| 4 | 2 | 1406 | 0.871 | 0.883 | 0.3114 | 0.9042 | 0.8645 | 0.895 |
| 2 | 2 | 416 | 0.846 | 0.868 | 0.3592 | 0.8969 | 0.8630 | 0.895 |
| 3 | 1 | 302 | 0.831 | 0.789 | 0.3930 | 0.8885 | 0.8647 | 0.886 |
| 2 | 1 | 166 | 0.827 | 0.804 | 0.4433 | 0.8771 | 0.8586 | 0.872 |
| 1 | 0 | 36 | 0.799 | 0.742 | 0.5059 | 0.8208 | 0.8055 | 0.832 |

Spearman rank correlation of each criterion with the final accuracy (20 candidates):

| Criterion | best val (100 ep) | mean val, last 10 ep | test |
|-----------|-------------------|----------------------|------|
| Official score (max val acc, 3 epochs) | 0.575 | 0.511 | 0.565 |
| Validation accuracy at epoch 3 | 0.447 | 0.385 | 0.407 |
| TSE E=1 (minus training loss at epoch 3) | 0.804 | 0.665 | 0.750 |
| TSE E=3 (minus sum of 3 training losses) | 0.782 | 0.674 | 0.761 |

Noise: the mean standard deviation of the official score between two repeats of the same candidate is 0.0113 (mean absolute difference 0.016, maximum 0.067 for (11,5): 0.831 then 0.898).

Extra check computed by hand from the table above (rounded values, all against the test accuracy):

- TSE E=1 and the number of parameters give almost the same ranking (Spearman 0.95). The number of parameters alone predicts the test accuracy with 0.77, as well as TSE (0.75). The official score is at 0.57.
- On the 15 candidates with k >= 4: official score 0.06, TSE E=1 0.44, number of parameters 0.48. On the 13 candidates with more than 5000 parameters: official score -0.07, TSE 0.25, parameters 0.29.
- Both the official score and TSE pick (12,4) first (test 0.919). The best test accuracy is (6,5) with 0.921.
- With 1000 test images, a test difference below 1 point is about one binomial standard deviation and cannot be distinguished.

## Reading

- The official criterion separates weak candidates from strong ones, but does not rank the strong ones.
- TSE ranks better over the 20 candidates, but mostly because the training loss decreases with model size. On these data it shows no information beyond model size. I do not conclude that TSE is better.
- One training per candidate is not enough: the reference itself is noisy (best validation accuracy against test: 0.62).

## Technical findings along the way

- The official model `model(k,c)[0]` is not the architecture as written in the paper text: it has BatchNorm and ReLU after the first convolution and no min-max rescaling inside the model. With (9,4) it has 26986 parameters, against 26950 for a model built from the paper text. The effect on accuracy is not measured.
- In the official code, the final training is float followed by full-integer post-training quantization, while the search uses quantization-aware training (the QAT line is commented out in `train_resulting_architecture_process`).
- Saving then reloading the best `.keras` checkpoint hung forever with this model; the script keeps the best weights in memory instead.
- One search replay takes about 30 to 50 seconds per candidate on this laptop.

## Next steps

1. Repeat the final training (`python h0_run.py run --train-reps 3`) to average out the noise of the reference.
2. Redo the analysis at comparable model size (candidates with similar parameter count or MACC, or a partial correlation removing the effect of parameters).
3. Decide on replacing the criterion (hypothesis H1) only after that.

## Reproducibility (pass 1)

- Exact script: `scripts/h0_run.py`, identical to `scripts/archive/h0_run_pass1.py` (sha256 `b3ef0cf29478ff3b25e10720621d53150e49a64102586127f29786f3b892a08a`). `scripts/archive/h0_run_v1_not_used.py` is an earlier version that produced no result.
- `scripts/GatewayNAS_official_copy.py` is an unmodified copy of the official GatewayNAS code (Garavagno et al., CC-BY 4.0, https://github.com/AndreaMattiaGaravagno/GatewayNAS), sha256 `efa333f2c37144d5450719c14d3e39772a77112a8bda0e382bba4d2c9671119c`.
- Datasets are not included: the paths are read from the Melanoma search script of my reproduction repository.
- Environment: `results/environment_pass1.txt` (conda environment `gatewaynas`, TensorFlow 2.15, CPU only).
- Commands: `conda activate gatewaynas`, then from `scripts`: `python h0_run.py check`, `python h0_run.py run`, `python h0_run.py analyze`.
- Git tag of this state: `h0-pass1`.
