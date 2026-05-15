"""Fit combinatorial Ridge on 20K data and emit Rust constants for eval.rs.

Output goes to stdout; pipe to a file or splice into eval.rs.
Pairs are filtered to those with >= 1% non-zero rate (same as mode_combinatorial).
"""

import argparse
import numpy as np
from sklearn.linear_model import Ridge


def load_data(path):
    with open(path) as f:
        header = f.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return data[:, :-1], data[:, -1], header[:-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="regression/data/training_data_20k.csv")
    parser.add_argument("--alpha", type=float, default=100.0)
    parser.add_argument("--filter-moon", action="store_true", default=True)
    args = parser.parse_args()

    X, y, all_names = load_data(args.input)

    # Split off the 35 hand-crafted features from any raw card columns
    n_total = X.shape[1]
    if n_total > 40:
        X_feat = X[:, n_total - 35:]
        feat_names = all_names[n_total - 35:]
    else:
        X_feat = X
        feat_names = all_names

    if args.filter_moon:
        mask = (y == 0) | (y == 26)
        X_feat = X_feat[~mask]
        y = y[~mask]

    n_feat = X_feat.shape[1]
    assert n_feat == 35, f"expected 35 base features, got {n_feat}"

    # Drop features that are co-linear with the bias in training data.
    # ai_has_lead (idx 21) is always 1 in training (hero always on lead at the
    # snapshot). ai_has_lead_x_top_card_count (idx 26) inherits the same issue.
    # Zero them out — Ridge will fit ~0 coefficients and pairs involving them
    # will fail the 1% non-zero filter, naturally removing them from the model.
    DROPPED_INDICES = (21, 26)
    print(f"// (drop training info: zeroed feature indices {DROPPED_INDICES})", flush=False)
    for di in DROPPED_INDICES:
        X_feat[:, di] = 0.0

    # Build pair products with the same filter
    pair_indices = []
    pair_columns = []
    for i in range(n_feat):
        for j in range(i + 1, n_feat):
            prod = X_feat[:, i] * X_feat[:, j]
            if np.mean(prod != 0) >= 0.01:
                pair_indices.append((i, j))
                pair_columns.append(prod)

    X_combo = np.column_stack([X_feat] + pair_columns)
    n_pairs = len(pair_indices)

    # Use the full filtered data — we want the best model for deployment,
    # not a train/test split fit
    model = Ridge(alpha=args.alpha).fit(X_combo, y)
    coefs = model.coef_
    bias = float(model.intercept_)

    # Sanity check
    y_pred = model.predict(X_combo)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2_train = 1 - ss_res / ss_tot

    # Emit Rust code
    print(f"// Combinatorial Ridge (alpha={args.alpha}) trained on full filtered 20K data.")
    print(f"// Base features = 35, pairwise products = {n_pairs}, total = {35 + n_pairs}.")
    print(f"// Train R^2 (no holdout): {r2_train:.4f}")
    print()
    print(f"pub const COMBO_BIAS: f64 = {bias:.10};")
    print()
    print("pub const COMBO_BASE_WEIGHTS: [f64; 35] = [")
    for i in range(n_feat):
        print(f"    {coefs[i]:.10},  // {feat_names[i]}")
    print("];")
    print()
    print(f"pub const COMBO_PAIR_WEIGHTS: &[(usize, usize, f64)] = &[")
    for k, (i, j) in enumerate(pair_indices):
        w = coefs[n_feat + k]
        print(f"    ({i}, {j}, {w:.10}),  // {feat_names[i]} x {feat_names[j]}")
    print("];")


if __name__ == "__main__":
    main()
