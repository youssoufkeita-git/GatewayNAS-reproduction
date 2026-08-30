"""
patch_stratified_split_v4.py

Extends the v3 stratification patch: instead of ONE fixed stratified
split reused for both search and final training, computes TWO separate
stratified splits matching the paper's Section V.D text, which
specifies DIFFERENT validation fractions for the two phases:
  - Search phase: 30% validation split
  - Final training phase: 10% validation split (= the val_split
    constructor argument, which already defaulted to 0.1)

Requires the v3 patch to already be applied (this script locates and
replaces the v3-patched blocks). Run AFTER patch_stratified_split_v3.py,
never on an unpatched file.

Usage:
    cd ~/workspace/GatewayNAS/active/official_source
    python patch_stratified_split_v4.py

Makes NO changes if any expected anchor can't be found exactly once.
"""

INIT_START_STRIPPED = "# PATCHED: stratified train/val split computed ONCE here (not"
INIT_END_STRIPPED = "split_rng.shuffle(self.val_idx)"

LOAD_FN_DEF_STRIPPED = "def load_time_series_train_and_val(self, batch_size, cache) :"
LOAD_FN_RETURN_STRIPPED = "return train_ds, val_ds"

LOAD_TRAIN_VAL_SETS_DEF_STRIPPED = "def load_training_and_validation_sets(self, batch_size=1, cache=False) :"
LOAD_TRAIN_VAL_SETS_RETURN_STRIPPED = (
    "return self.load_images_train_and_val(batch_size, cache) if not "
    "self.path_to_images==None else self.load_time_series_train_and_val(batch_size, cache)"
)

FINAL_TRAIN_CALL_STRIPPED = "train_ds, val_ds = self.load_training_and_validation_sets(batch_size, cache=self.cache)"

NEW_INIT_BLOCK = '''        # PATCHED (v4): TWO separate stratified splits computed ONCE
        # here, matching the paper's Section V.D text which specifies
        # DIFFERENT validation splits for the two phases: 30% during
        # search, 10% (= val_split arg) during final training. The
        # unpatched code (and the earlier v3 patch) used a SINGLE
        # val_split reused for both phases -- this discrepancy was
        # identified via pipeline audit and is tested here for the
        # first time (Run 6).
        if path_to_images is None and y is not None :
            def _stratified_split(y_data, split_fraction, seed) :
                labels_ = np.argmax(y_data, axis=1)
                classes_ = np.unique(labels_)
                rng_ = np.random.default_rng(seed=seed)
                class_indices_ = {}
                for class_idx_ in classes_ :
                    idx_ = np.where(labels_ == class_idx_)[0]
                    rng_.shuffle(idx_)
                    class_indices_[class_idx_] = idx_
                n_total_ = len(labels_)
                desired_val_total_ = int(round(n_total_ * split_fraction))
                base_val_counts_ = {c: len(class_indices_[c]) * split_fraction for c in classes_}
                floor_val_counts_ = {c: int(np.floor(base_val_counts_[c])) for c in classes_}
                remainder_ = desired_val_total_ - sum(floor_val_counts_.values())
                fractional_parts_ = sorted(
                    classes_,
                    key=lambda c: (base_val_counts_[c] - floor_val_counts_[c]),
                    reverse=True
                )
                final_val_counts_ = dict(floor_val_counts_)
                for c in fractional_parts_[:max(remainder_, 0)] :
                    final_val_counts_[c] += 1
                train_idx_, val_idx_ = [], []
                for class_idx_ in classes_ :
                    idx_ = class_indices_[class_idx_]
                    n_val_ = final_val_counts_[class_idx_]
                    val_idx_.extend(idx_[:n_val_])
                    train_idx_.extend(idx_[n_val_:])
                train_idx_ = np.array(train_idx_)
                val_idx_ = np.array(val_idx_)
                rng_.shuffle(train_idx_)
                rng_.shuffle(val_idx_)
                return train_idx_, val_idx_

            # Search phase: 30% validation split, per paper Section V.D
            self.search_train_idx, self.search_val_idx = _stratified_split(y, 0.30, seed=42)
            # Final training phase: val_split (constructor arg, default
            # 0.1 = 10%, matching the paper's final-training value)
            self.final_train_idx, self.final_val_idx = _stratified_split(y, val_split, seed=43)
'''

NEW_LOAD_FN = '''    def load_time_series_train_and_val(self, batch_size, cache, use_final_split=False) :
        # PATCHED (v4): selects the appropriate precomputed stratified
        # split depending on which phase is calling -- search phase uses
        # the 30% split, final training uses the val_split (10%) split,
        # per the paper's Section V.D text.
        if use_final_split :
            train_idx, val_idx = self.final_train_idx, self.final_val_idx
        else :
            train_idx, val_idx = self.search_train_idx, self.search_val_idx

        x_train, y_train = self.x[train_idx], self.y[train_idx]
        x_val, y_val = self.x[val_idx], self.y[val_idx]

        train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(1000).batch(batch_size)
        val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(batch_size)

        if self.cache :
            train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
            val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
        else :
            train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
            val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

        return train_ds, val_ds
'''

NEW_LOAD_TRAIN_VAL_SETS = '''    def load_training_and_validation_sets(self, batch_size=1, cache=False, use_final_split=False) :
        return self.load_images_train_and_val(batch_size, cache) if not self.path_to_images==None else self.load_time_series_train_and_val(batch_size, cache, use_final_split=use_final_split)
'''

NEW_FINAL_TRAIN_CALL_LINE = "        train_ds, val_ds = self.load_training_and_validation_sets(batch_size, cache=self.cache, use_final_split=True)\n"


def find_line(lines, target_stripped, label):
    matches = [i for i, ln in enumerate(lines) if ln.strip() == target_stripped]
    if len(matches) == 0:
        print(f"NO CHANGES MADE. Could not find line for '{label}' "
              f"(stripped: {target_stripped!r}).")
        return None
    if len(matches) > 1:
        print(f"ABORTING: found {len(matches)} lines for '{label}', "
              f"expected exactly 1. Line numbers (0-indexed): {matches}")
        return None
    return matches[0]


def main():
    path = "GatewayNAS.py"
    with open(path, "r") as f:
        lines = f.readlines()

    init_start = find_line(lines, INIT_START_STRIPPED, "__init__ v3 block start")
    if init_start is None:
        return
    init_end = None
    for i in range(init_start, len(lines)):
        if lines[i].strip() == INIT_END_STRIPPED:
            init_end = i
            break
    if init_end is None:
        print("NO CHANGES MADE. Found v3 __init__ block start but not its end line.")
        return

    def_idx = find_line(lines, LOAD_FN_DEF_STRIPPED, "load_time_series_train_and_val def")
    if def_idx is None:
        return
    return_idx = None
    for i in range(def_idx + 1, len(lines)):
        if lines[i].strip() == LOAD_FN_RETURN_STRIPPED:
            return_idx = i
            break
    if return_idx is None:
        print("NO CHANGES MADE. Found load_time_series_train_and_val def but not its return line.")
        return

    ltvs_def_idx = find_line(lines, LOAD_TRAIN_VAL_SETS_DEF_STRIPPED, "load_training_and_validation_sets def")
    if ltvs_def_idx is None:
        return
    ltvs_return_idx = None
    for i in range(ltvs_def_idx + 1, len(lines)):
        if lines[i].strip() == LOAD_TRAIN_VAL_SETS_RETURN_STRIPPED:
            ltvs_return_idx = i
            break
    if ltvs_return_idx is None:
        print("NO CHANGES MADE. Found load_training_and_validation_sets def but not its return line.")
        return

    final_call_idx = find_line(lines, FINAL_TRAIN_CALL_STRIPPED, "final training call site")
    if final_call_idx is None:
        return

    print(f"Found __init__ v3 block: lines {init_start+1}-{init_end+1}")
    print(f"Found load_time_series_train_and_val: lines {def_idx+1}-{return_idx+1}")
    print(f"Found load_training_and_validation_sets: lines {ltvs_def_idx+1}-{ltvs_return_idx+1}")
    print(f"Found final training call site: line {final_call_idx+1}")

    spans = [
        (init_start, init_end),
        (def_idx, return_idx),
        (ltvs_def_idx, ltvs_return_idx),
        (final_call_idx, final_call_idx),
    ]
    spans_sorted = sorted(spans)
    for i in range(len(spans_sorted) - 1):
        if spans_sorted[i][1] >= spans_sorted[i + 1][0]:
            print("ABORTING: detected overlapping regions, refusing to edit. "
                  "Please check the file manually.")
            return

    backup_path = path + ".bak_before_stratify_v4_patch"
    with open(backup_path, "w") as f:
        f.writelines(lines)
    print(f"Backup written to: {backup_path}")

    replacements = [
        (init_start, init_end, NEW_INIT_BLOCK.splitlines(keepends=True)),
        (def_idx, return_idx, NEW_LOAD_FN.splitlines(keepends=True)),
        (ltvs_def_idx, ltvs_return_idx, NEW_LOAD_TRAIN_VAL_SETS.splitlines(keepends=True)),
        (final_call_idx, final_call_idx, [NEW_FINAL_TRAIN_CALL_LINE]),
    ]
    replacements.sort(key=lambda r: r[0], reverse=True)

    new_lines = list(lines)
    for start, end, new_content in replacements:
        new_lines[start:end + 1] = new_content

    with open(path, "w") as f:
        f.writelines(new_lines)

    print(f"Patched {path}:")
    print("  1. __init__ now computes TWO stratified splits (30% search / val_split final)")
    print("  2. load_time_series_train_and_val() accepts use_final_split to pick the right one")
    print("  3. load_training_and_validation_sets() passes use_final_split through")
    print("  4. train_resulting_architecture_process's call now passes use_final_split=True")


if __name__ == "__main__":
    main()
