"""
prepare_cwru.py

Builds x_train.npy / y_train.npy / x_test.npy / y_test.npy for the
GatewayNAS Table VIII experiment (search_with_time_series.py), following
the CWRU preprocessing protocol described in Section IV of BearingNAS
(Garavagno et al., 2026, arXiv:2607.18287), which cites GatewayNAS [27]
as reference and reports numbers (99.5% accuracy, RAM ratio implying
13.5 KiB) that match GatewayNAS's Table VIII exactly.

============================ CONFIDENCE LEVELS ============================
CONFIRMED (from BearingNAS Section IV, verified against the official CWRU
Bearing Data Center site https://engineering.case.edu/bearingdatacenter):
  - 10-class configuration: Normal + Ball(0.007/0.014/0.021) +
    InnerRace(0.007/0.014/0.021) + OuterRace@3,6,12 o'clock(0.007 only)
  - Drive-End sensor, 0 HP / 1797 rpm load condition only
  - Signal downsampled to 12 kHz
  - 200 non-overlapping segments per class, 512 samples per segment
  - Data shape expected by GatewayNAS's own script: (batch, 1, n_samples, n_channels)

NOT CONFIRMED — ASSUMPTIONS TO VALIDATE BEFORE TRUSTING RESULTS AGAINST
TABLE VIII:
  - This exact preprocessing protocol is corroborated (via the 99.5% accuracy
    match and the 1.93x RAM ratio -> ~13.5 KiB match) but NOT explicitly
    stated word-for-word as "reused from GatewayNAS" anywhere in either paper.
  - Train/test split ratio for THIS (GatewayNAS) experiment is NOT specified
    anywhere. GatewayNAS.search_with_time_series.py just loads pre-made
    x_train/y_train/x_test/y_test — it does not build them. BearingNAS uses
    a 70/10/20 CHRONOLOGICAL split, but that is BearingNAS's own choice for
    ITS OWN experiment, not confirmed to be GatewayNAS's.
    -> Default here: 80/20 stratified, NOT chronological. CHANGE THIS if a
       better source is found (e.g. via the CWRU citation ref [52] Smith &
       Randall, or if a supervisor / author response confirms otherwise).
  - Segment selection: "first 200 non-overlapping segments" vs "randomly
    sampled 200 segments" is not specified. Default here: first 200
    contiguous non-overlapping windows from the start of the signal
    (simplest, most literal reading of "non-overlapping segments").
=============================================================================
"""

import os
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

# --------------------------------------------------------------------------
# 1. Raw file registry (verified directly against
#    https://engineering.case.edu/bearingdatacenter, 0 HP / 1797 rpm column)
# --------------------------------------------------------------------------
# Each entry: class_name -> (cwru_file_id, source_sampling_rate_hz)
# All Drive-End fault files are natively 12 kHz already.
# The Normal baseline file (97.mat) is natively 48 kHz and must be
# downsampled to 12 kHz to match, per BearingNAS's stated protocol.
RAW_FILES = {
    "Normal":          (97,  48000),
    "IR_0.007":        (105, 12000),
    "IR_0.014":        (169, 12000),
    "IR_0.021":        (209, 12000),
    "Ball_0.007":      (118, 12000),
    "Ball_0.014":      (185, 12000),
    "Ball_0.021":      (222, 12000),
    "OR_0.007_at3":    (144, 12000),
    "OR_0.007_at6":    (130, 12000),
    "OR_0.007_at12":   (156, 12000),
}

CLASS_NAMES = list(RAW_FILES.keys())  # fixes label ordering 0..9
TARGET_FS = 12000
SEGMENT_LEN = 512
TRAIN_FRACTION = 0.8  # ASSUMPTION — see header notes

# --------------------------------------------------------------------------
# DEVIATION FROM BEARINGNAS TEXT, DOCUMENTED HERE:
# BearingNAS states "200 non-overlapping segments per class". In practice,
# the real Normal baseline file (97.mat) is only ~5.08s long at its native
# 48 kHz, vs ~10.1-10.2s for the 9 fault files (already natively 12 kHz).
# After downsampling Normal to 12 kHz, only 119 non-overlapping 512-sample
# segments are available from it — not 200.
#
# Decision: rather than introduce undocumented overlap for Normal only
# (which would break the "non-overlapping" property BearingNAS explicitly
# states, presumably to avoid correlated/leaky segments), we compute
# SEGMENTS_PER_CLASS dynamically as the minimum available across all 10
# classes, and apply that same count to every class. This preserves both
# "non-overlapping" and "balanced" exactly as described; only the literal
# number "200" (never justified as significant in either paper) is not
# preserved. GatewayNAS's own paper says nothing about segment count for
# CWRU, so there is no stronger source to defer to on this point.
# --------------------------------------------------------------------------
SEGMENTS_PER_CLASS = None  # resolved at runtime, see build_dataset()

RAW_DIR = "../../datasets/CWRU/raw"     # expects <id>.mat, e.g. 97.mat
OUT_DIR = "../../datasets/CWRU"         # x_train.npy etc. written here


def load_de_channel(mat_path: str, file_id: int) -> np.ndarray:
    """Load the Drive-End accelerometer channel from a CWRU .mat file.

    CWRU variable names follow the pattern X<file_id_zero_padded_3>_DE_time,
    e.g. file 97 -> 'X097_DE_time', file 105 -> 'X105_DE_time'.
    Falls back to scanning for any key containing 'DE_time' in case the
    zero-padding convention differs for a given file.
    """
    data = loadmat(mat_path)
    key_guess = f"X{file_id:03d}_DE_time"
    if key_guess in data:
        return data[key_guess].squeeze().astype(np.float64)

    candidates = [k for k in data.keys() if "DE_time" in k]
    if len(candidates) == 1:
        return data[candidates[0]].squeeze().astype(np.float64)
    raise KeyError(
        f"Could not find DE_time variable in {mat_path}. "
        f"Keys present: {list(data.keys())}"
    )


def downsample_if_needed(signal: np.ndarray, fs: int, target_fs: int) -> np.ndarray:
    if fs == target_fs:
        return signal
    if fs % target_fs != 0:
        # Use polyphase resampling for non-integer ratios (robust default).
        gcd = np.gcd(fs, target_fs)
        up, down = target_fs // gcd, fs // gcd
        return resample_poly(signal, up, down)
    factor = fs // target_fs
    return resample_poly(signal, 1, factor)


def segment_signal(signal: np.ndarray, seg_len: int, n_segments: int) -> np.ndarray:
    """First n_segments non-overlapping windows of seg_len samples."""
    max_possible = len(signal) // seg_len
    if max_possible < n_segments:
        raise ValueError(
            f"Signal too short: only {max_possible} non-overlapping "
            f"{seg_len}-sample segments available, need {n_segments}."
        )
    usable = signal[: n_segments * seg_len]
    return usable.reshape(n_segments, seg_len)


def build_dataset():
    # --- Pass 1: load + downsample every class, find the true bottleneck ---
    signals = {}
    for class_name in CLASS_NAMES:
        file_id, fs = RAW_FILES[class_name]
        mat_path = os.path.join(RAW_DIR, f"{file_id}.mat")
        if not os.path.exists(mat_path):
            raise FileNotFoundError(
                f"Missing {mat_path}. Download it from "
                f"https://engineering.case.edu/sites/default/files/{file_id}.mat "
                f"and place it under {RAW_DIR}/"
            )

        signal = load_de_channel(mat_path, file_id)
        signal = downsample_if_needed(signal, fs, TARGET_FS)
        signals[class_name] = signal

    max_segments_per_class = {
        name: len(sig) // SEGMENT_LEN for name, sig in signals.items()
    }
    n_segments = min(max_segments_per_class.values())
    bottleneck_class = min(max_segments_per_class, key=max_segments_per_class.get)

    print("Per-class max non-overlapping segments available:")
    for name, n in max_segments_per_class.items():
        flag = "  <- bottleneck, sets the count for ALL classes" if name == bottleneck_class else ""
        print(f"  {name:16s}: {n}{flag}")
    print(f"\nUsing {n_segments} segments/class (BearingNAS text says 200; "
          f"real Normal recording only supports {max_segments_per_class[bottleneck_class]} "
          f"— see DEVIATION note in file header).\n")

    # --- Pass 2: segment every class using the same, data-driven count ---
    all_segments = []
    all_labels = []
    for class_idx, class_name in enumerate(CLASS_NAMES):
        segments = segment_signal(signals[class_name], SEGMENT_LEN, n_segments)
        all_segments.append(segments)
        all_labels.append(np.full(n_segments, class_idx, dtype=np.int64))

        file_id = RAW_FILES[class_name][0]
        print(f"[{class_name}] file {file_id}.mat -> "
              f"{segments.shape[0]} segments of {segments.shape[1]} samples")

    X = np.concatenate(all_segments, axis=0)          # (n_classes * n_segments, 512)
    y_int = np.concatenate(all_labels, axis=0)         # (n_classes * n_segments,) integer labels

    # Shape expected by search_with_time_series.py: (batch, 1, n_samples, n_channels)
    X = X[:, np.newaxis, :, np.newaxis].astype(np.float32)  # (2000, 1, 512, 1)

    # One-hot encode labels: GatewayNAS.py derives num_classes from y.shape[1]
    # (see: "self.num_classes = ... y.shape[1]"), so it expects 2D one-hot
    # labels (N, num_classes), not 1D integer class indices. Confirmed by
    # the IndexError raised on the first real run attempt with 1D labels.
    n_classes = len(CLASS_NAMES)
    y = np.zeros((len(y_int), n_classes), dtype=np.float32)
    y[np.arange(len(y_int)), y_int] = 1.0

    # Stratified shuffle + split (ASSUMPTION: 80/20, see header notes)
    rng = np.random.default_rng(seed=42)
    train_idx, test_idx = [], []
    for class_idx in range(n_classes):
        idx = np.where(y_int == class_idx)[0]
        rng.shuffle(idx)
        n_train = int(len(idx) * TRAIN_FRACTION)
        train_idx.extend(idx[:n_train])
        test_idx.extend(idx[n_train:])

    train_idx = np.array(train_idx)
    test_idx = np.array(test_idx)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    x_train, y_train = X[train_idx], y[train_idx]
    x_test, y_test = X[test_idx], y[test_idx]

    # PATCHED (Run 5 ablation): min-max standardization to [0,1],
    # computed on the TRAIN set only and applied identically to train
    # and test. The paper (Section III.B) describes a "preprocessing
    # cell" applying min-max standardization as the first step of the
    # architecture, explicitly to improve gradient descent convergence.
    # GatewayNAS.py's model() function does NOT actually implement this
    # -- verified by inspection: no Rescaling/Normalization layer exists,
    # only BatchNormalization() between conv layers (which normalizes
    # activations, not raw input). Raw accelerometer segments were
    # previously saved un-normalized (range roughly [-3.3, 3.7]). This
    # was identified early but never tested via ablation until Run 5.
    train_min = x_train.min()
    train_max = x_train.max()
    print(f"\nMin-max normalization (from train set only): "
          f"min={train_min:.6f}, max={train_max:.6f}")
    x_train = (x_train - train_min) / (train_max - train_min)
    x_test = (x_test - train_min) / (train_max - train_min)
    # Note: x_test is NOT clipped to [0,1] -- test segments outside the
    # train set's observed range will fall slightly outside [0,1], which
    # is expected and correct (no test-set information leaks into the
    # normalization parameters).

    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, "x_train.npy"), x_train)
    np.save(os.path.join(OUT_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(OUT_DIR, "x_test.npy"), x_test)
    np.save(os.path.join(OUT_DIR, "y_test.npy"), y_test)

    print("\nSaved:")
    print(f"  x_train {x_train.shape}  y_train {y_train.shape}")
    print(f"  x_test  {x_test.shape}  y_test  {y_test.shape}")
    print(f"  -> {OUT_DIR}/")


if __name__ == "__main__":
    build_dataset()
