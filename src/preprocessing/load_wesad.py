import os
import pickle
import numpy as np

def load_wesad(raw_dir):
    """
    Robust WESAD loader:
    - loads wrist signals (ACC, EDA, BVP, TEMP) when available
    - aligns labels to signal length by nearest-index resampling of data['label']
    - keeps only labels 1(baseline),2(stress),3(amusement), maps stress->1 else 0
    Returns X (n_samples, n_features), y (n_samples,)
    """
    X_all, y_all = [], []
    subjects = [f for f in os.listdir(raw_dir) if f.startswith("S")]
    print("Found subjects:", subjects)
    for subj in subjects:
        path = os.path.join(raw_dir, subj, subj + ".pkl")
        if not os.path.exists(path):
            print(f"Missing file: {path}, skipping.")
            continue
        with open(path, "rb") as f:
            data = pickle.load(f, encoding="latin1")

        # collect wrist signals if present
        wrist = data.get("signal", {}).get("wrist", {})
        # prefer these sensors; if missing, skip subject
        if not wrist:
            print(f"Subject {subj}: no wrist signal, skipping.")
            continue

        # extract signals (default to empty arrays if missing)
        acc = wrist.get("ACC")
        eda = wrist.get("EDA")
        bvp = wrist.get("BVP")
        temp = wrist.get("TEMP")

        # require at least one signal
        signals = []
        if acc is not None:
            # flatten ACC to three channels
            acc = np.asarray(acc)
            if acc.ndim == 1:
                acc = acc.reshape(-1, 1)
            signals.append(acc if acc.ndim == 2 else acc.reshape(-1, acc.shape[-1]))
        if eda is not None:
            signals.append(np.asarray(eda).reshape(-1, 1))
        if bvp is not None:
            signals.append(np.asarray(bvp).reshape(-1, 1))
        if temp is not None:
            signals.append(np.asarray(temp).reshape(-1, 1))

        if not signals:
            print(f"Subject {subj}: no usable wrist signals, skipping.")
            continue

        # truncate all signals to their minimum length
        lengths = [s.shape[0] for s in signals]
        min_len = min(lengths)
        signals = [s[:min_len] for s in signals]

        # build feature matrix
        X = np.hstack(signals)  # shape (min_len, n_features)

        # get global label array and resample/align to X length
        labels_global = data.get("label")
        if labels_global is None or len(labels_global) == 0:
            print(f"Subject {subj}: no label array, skipping.")
            continue
        labels_global = np.asarray(labels_global)

        # map labels_global to X indices by nearest-index sampling
        # handle case labels_global shorter/longer than min_len
        idx = np.linspace(0, len(labels_global) - 1, num=min_len).astype(int)
        labels_aligned = labels_global[idx]

        # keep only activity labels 1,2,3 (some datasets use 0 as unlabeled)
        mask = (labels_aligned == 1) | (labels_aligned == 2) | (labels_aligned == 3)
        X_masked = X[mask]
        labels_masked = labels_aligned[mask]

        print(f"Subject {subj}: label counts after mask: {np.unique(labels_masked, return_counts=True)}")

        if X_masked.size == 0:
            print(f"Subject {subj}: no labeled samples after masking, skipping.")
            continue

        # binary mapping: stress(2)->1, else 0
        y_bin = np.where(labels_masked == 2, 1, 0)
        print(f"Subject {subj}: binary label counts: {np.unique(y_bin, return_counts=True)}")

        X_all.append(X_masked)
        y_all.append(y_bin)

    if len(X_all) == 0:
        raise RuntimeError("No valid data found in WESAD subjects after alignment/masking.")

    return np.vstack(X_all), np.hstack(y_all)
