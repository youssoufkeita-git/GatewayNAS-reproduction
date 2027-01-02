# Algorithm 3 stability study, step 2 on CIFAR-10: seed noise of the search score

Date of the run: 2 January 2027 (pilot 52.9 minutes, seed-noise measurement 165.3 minutes).
Scripts: `scripts/step2_seed_noise.py` (commit 4480127, pilot), `scripts/cifar10_pilot_select.py`
(commit 28e89a8) and `scripts/step2_seed_noise_cifar10.py` (commit 06d6feb, committed before the
measurement). Config: `scripts/cifar10_search_config.py` (commit a0ee6d9). Data:
`results/cifar10_pilot/step2_search.jsonl` (21 records), `results/cifar10/step2_search.jsonl`
(50 records). Outputs: `results/cifar10_pilot_output.txt`, `results/cifar10_step2_output.txt`.

The evaluation is the official GatewayNAS search evaluation of one cell, replayed as in H0 and in the
Melanoma step 2 (QAT model, batch 16, lr 1e-3, 3 epochs of 1 `fit` each, 30% validation, split seed 11,
score = max val accuracy over the 3 epochs rounded to 3 decimals). The seed controls the weight
initialisation only: the fingerprint of the first 5 training batches is identical in the 50 runs (one
distinct value), as on Melanoma. Dataset: CIFAR-10, 50,000 training images, 10 classes, input 32x32x3.

## Question

Does the search score of CIFAR-10 show the same seed noise as on Melanoma, and is it large compared with
the gaps between the best cells?

## Design

A pilot first, so that the cells come from CIFAR-10 and not from Melanoma. Pilot: 21 cells (the 20 H0 cells
plus (15,4)), one seed (100, different from the measurement seeds). Rule fixed before the pilot (commit
a0ee6d9): the 10 cells of the measurement are the 7 best pilot scores plus the cells ranked 10, 14 and 18.
Result: (16,4) (15,4) (11,5) (14,5) (10,4) (8,5) (12,4) (6,3) (4,4) (2,2). Pilot predictions: Spearman
between the pilot score and the parameter count at least 0.8 (true: 0.966), at least 3 cells within 0.02 of
the best (true: 5). Measurement: 10 cells x 5 seeds (0 to 4) = 50 evaluations, about 3 minutes each.
Decision rule as in the Melanoma step 2: negligible if sigma < gap/2 AND corr >= 0.8; worrying if
sigma > gap/2 OR corr < 0.5; intermediate otherwise.

## Predictions written before the measurement, and their outcome

| # | Prediction | Outcome |
|---|------------|---------|
| P1 | sigma between 0.005 and 0.020 | **False**: 0.0220 |
| P2 | gap below 0.010 | **False**: 0.0132 |
| P3 | sigma > gap/2 | True: 0.0220 against 0.0066 |
| P4 | corr >= 0.7 | True: 0.814 (minimum over the 10 seed pairs: 0.685) |
| P5 | at least 2 different cells are the best in at least one seed | True: 3 winners |

P1 was partly informed by two earlier scores of (15,4) (0.672 and 0.656). The noise is larger than
predicted, and the two best cells are further apart than predicted.

## Results

| Rank | (k,c) | Params | Mean | Std | Min | Max |
|------|-------|--------|------|-----|-----|-----|
| 1 | (16,4) | 83,314 | 0.6718 | 0.0137 | 0.659 | 0.690 |
| 2 | (15,4) | 74,755 | 0.6586 | 0.0162 | 0.635 | 0.672 |
| 3 | (12,4) | 47,287 | 0.6462 | 0.0219 | 0.617 | 0.673 |
| 4 | (10,4) | 33,581 | 0.6292 | 0.0129 | 0.613 | 0.643 |
| 5 | (14,5) | 99,659 | 0.6258 | 0.0241 | 0.602 | 0.663 |
| 6 | (11,5) | 63,214 | 0.6056 | 0.0303 | 0.574 | 0.642 |
| 7 | (8,5) | 32,931 | 0.5776 | 0.0256 | 0.536 | 0.604 |
| 8 | (6,3) | 7,015 | 0.5142 | 0.0174 | 0.486 | 0.530 |
| 9 | (4,4) | 5,635 | 0.5014 | 0.0422 | 0.429 | 0.533 |
| 10 | (2,2) | 472 | 0.3322 | 0.0163 | 0.311 | 0.352 |

- sigma = 0.0220 (0.0087 on Melanoma). Gap between the two best cells = 0.0132 (half gap 0.0066).
  corr = 0.814 (0.090 on Melanoma).
- Verdict by the rule fixed in advance: **WORRYING**, because sigma > gap/2. The correlation alone
  (0.814) would not have triggered it.
- Best cell in each seed (unrounded score): seed 0 (15,4), seed 1 (12,4), seeds 2, 3 and 4 (16,4).
  The cell with the best 5-seed mean, (16,4), wins 3 of 5 seeds.
- Arithmetic only (assumes independent seeds, not measured): the std of a mean of 3 evaluations would be
  0.0127 and of 5 evaluations 0.0099, still above the half gap of 0.0066. Reaching the half gap would
  take about 11 evaluations.
- Information only: the minimum validation loss over the 3 epochs has a mean rank correlation between
  seeds of 0.813, the same as the official score (0.814).

## What this establishes

- On CIFAR-10 the noise of one search evaluation is about 0.022 (1 std), 2.5 times the Melanoma value, and
  it varies a lot between cells (0.013 for (10,4) up to 0.042 for (4,4), where one seed gives 0.429 against
  0.500 to 0.533 for the other four).
- The ranking between groups of cells repeats from seed to seed (corr 0.814): large cells come first and
  the smallest cells last, whatever the seed. The noise matters inside the group of the top cells: the gaps
  between neighbouring cells of the top 4 are 0.012 to 0.017, about 0.5 to 0.8 of one std.
- The search score follows the model size closely in the pilot (Spearman 0.966 with the parameter count).
  The three cells with c = 5 rank below c = 4 cells of smaller size, for example (14,5) with 99,659
  parameters has a lower mean (0.6258) than (10,4) with 33,581 (0.6292). This is observed here and not
  explained.
- Unlike Melanoma, the best-mean cell is also the most frequent winner, so the selection is less random at the
  top than on Melanoma. It is still not the same cell in every seed.

## What this does not establish

- That a wrong choice costs test accuracy. No full training was done on CIFAR-10 yet: the references of
  H0 exist for Melanoma only.
- That the three cells with the lowest search scores would also be lowest after 100 epochs.
- Anything beyond these 10 cells, which were chosen from a one-seed pilot (on a different seed), and
  beyond the 3-epoch search score: the path of the GatewayNAS algorithm is not simulated.
- The std values themselves: each comes from 5 values and is uncertain by about 35%; the mean of the 10
  is steadier.

## Next

Full trainings (3 per cell, paper protocol, as in H0) of the 7 cells that can be selected, then step 3a on
CIFAR-10 (regret and repeatability for the five scoring rules). The three lowest cells, (6,3), (4,4) and
(2,2), have a best recorded score of 0.533, below the lowest score of (16,4) over the 5 seeds (0.659), so
no rule based on the official score can select them. The validation loss rule is checked by the step 3a
script, which reports any pick of a cell without a reference.
