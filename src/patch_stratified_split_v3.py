"""
patch_stratified_split_v3.py

Same two-part patch as v2 (stratified split computed once in __init__,
consumed by a simplified load_time_series_train_and_val()), but located
via LINE-BOUNDARY detection (matching stripped line content) instead of
literal multi-line string matching. This makes it robust to files that
have whitespace-only "blank" lines (e.g. 8 trailing spaces) instead of
truly empty lines -- which is what broke v1/v2 against the real file.

Usage:
    cd ~/workspace/GatewayNAS/active/official_source
    python patch_stratified_split_v3.py

Makes NO changes if any expected anchor line can't be found exactly
once, or if the function boundaries look unexpected -- it will print
exactly what it found (or didn't) and stop rather than guess.
"""

INIT_ANCHOR_STRIPPED = (
    "self.num_classes = len(next(os.walk(path_to_images))[1]) "
    "if not path_to_images==None else y.shape[1]"
)

LOAD_FN_DEF_STRIPPED = "def load_time_series_train_and_val(self, batch_size, cache) :"
LOAD_FN_RETURN_STRIPPED = "return train_ds, val_ds"

STRATIFIED_SPLIT_INIT_LINES = """        # PATCHED: stratified train/val split computed ONCE here (not
        # per-call), so every candidate architecture evaluated during
        # search is compared on the SAME validation partition. The
        # unpatched code called tf.keras.utils.split_dataset() fresh
        # (no seed) inside load_time_series_train_and_val(), giving
        # each candidate a different, uncontrolled validation split --
        # a comparability bug on top of the split not being stratified
        # by class. Per-class val counts use floor() + remainder
        # distribution so the total matches round(N * val_split) exactly
        # (e.g. 950*0.1=95, not 100 from naive per-class round()), so
        # train/val sizes stay identical to the unpatched run.
        if path_to_images is None and y is not None :
            labels = np.argmax(y, axis=1)
            classes = np.unique(labels)
            split_rng = np.random.default_rng(seed=42)

            class_indices = {}
            for class_idx in classes :
                idx = np.where(labels == class_idx)[0]
                split_rng.shuffle(idx)
                class_indices[class_idx] = idx

            n_total = len(labels)
            desired_val_total = int(round(n_total * val_split))
            base_val_counts = {c: len(class_indices[c]) * val_split for c in classes}
            floor_val_counts = {c: int(np.floor(base_val_counts[c])) for c in classes}
            remainder = desired_val_total - sum(floor_val_counts.values())
            fractional_parts = sorted(
                classes,
                key=lambda c: (base_val_counts[c] - floor_val_counts[c]),
                reverse=True
            )
            final_val_counts = dict(floor_val_counts)
            for c in fractional_parts[:max(remainder, 0)] :
                final_val_counts[c] += 1

            train_idx, val_idx = [], []
            for class_idx in classes :
                idx = class_indices[class_idx]
                n_val = final_val_counts[class_idx]
                val_idx.extend(idx[:n_val])
                train_idx.extend(idx[n_val:])
            self.train_idx = np.array(train_idx)
            self.val_idx = np.array(val_idx)
            split_rng.shuffle(self.train_idx)
            split_rng.shuffle(self.val_idx)
"""

NEW_LOAD_FN = """    def load_time_series_train_and_val(self, batch_size, cache) :
        # PATCHED: uses the fixed stratified split computed once in
        # __init__ (self.train_idx / self.val_idx), so every candidate
        # architecture is evaluated on the identical validation partition.
        x_train, y_train = self.x[self.train_idx], self.y[self.train_idx]
        x_val, y_val = self.x[self.val_idx], self.y[self.val_idx]

        train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(1000).batch(batch_size)
        val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(batch_size)

        if self.cache :
            train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
            val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
        else :
            train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
            val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

        return train_ds, val_ds
"""


def find_line_indices(lines, target_stripped, label):
    matches = [i for i, ln in enumerate(lines) if ln.strip() == target_stripped]
    if len(matches) == 0:
        print(f"NO CHANGES MADE. Could not find any line matching "
              f"'{label}' (stripped content: {target_stripped!r}).")
        return None
    if len(matches) > 1:
        print(f"ABORTING: found {len(matches)} lines matching '{label}', "
              "expected exactly 1. Refusing to guess. Line numbers "
              f"(0-indexed): {matches}")
        return None
    return matches[0]


def main():
    path = "GatewayNAS.py"
    with open(path, "r") as f:
        lines = f.readlines()

    # --- Part 1: locate __init__ anchor line ---
    init_idx = find_line_indices(lines, INIT_ANCHOR_STRIPPED, "__init__ num_classes line")
    if init_idx is None:
        return

    # --- Part 2: locate load_time_series_train_and_val function boundaries ---
    def_idx = find_line_indices(lines, LOAD_FN_DEF_STRIPPED, "load_time_series_train_and_val def line")
    if def_idx is None:
        return

    # find the first "return train_ds, val_ds" AFTER the def line
    return_idx = None
    for i in range(def_idx + 1, len(lines)):
        if lines[i].strip() == LOAD_FN_RETURN_STRIPPED:
            return_idx = i
            break
    if return_idx is None:
        print("NO CHANGES MADE. Found the function definition but could "
              "not find its 'return train_ds, val_ds' line afterward.")
        return

    print(f"Found __init__ anchor at line {init_idx + 1} (1-indexed).")
    print(f"Found load_time_series_train_and_val spanning lines "
          f"{def_idx + 1}-{return_idx + 1} (1-indexed).")

    # --- Backup before any modification ---
    backup_path = path + ".bak_before_stratify_v3_patch"
    with open(backup_path, "w") as f:
        f.writelines(lines)
    print(f"Backup of original file written to: {backup_path}")

    # --- Apply patch 1: insert stratified split code after init_idx ---
    new_lines = lines[: init_idx + 1] + [STRATIFIED_SPLIT_INIT_LINES]

    # find where the load_time_series_train_and_val function starts/ends
    # in terms of the ORIGINAL line list, to correctly splice the rest
    remainder_after_init = lines[init_idx + 1 :]

    # locate def_idx / return_idx relative to remainder_after_init
    def_idx_rel = def_idx - (init_idx + 1)
    return_idx_rel = return_idx - (init_idx + 1)

    before_fn = remainder_after_init[:def_idx_rel]
    after_fn = remainder_after_init[return_idx_rel + 1 :]

    new_lines += before_fn + [NEW_LOAD_FN] + after_fn

    with open(path, "w") as f:
        f.writelines(new_lines)

    print(f"Patched {path}:")
    print("  1. __init__ now computes a fixed stratified split (self.train_idx / self.val_idx)")
    print("  2. load_time_series_train_and_val() now reuses that fixed split on every call")


if __name__ == "__main__":
    main()
