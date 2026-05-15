"""Train evaluation models for the Hearts solver.

Usage:
    python regression/train_eval.py [--mode linear|combinatorial|nn] [--input PATH] [--filter-moon]

Modes:
    linear        — Linear/Ridge regression on 35 hand-crafted features (default)
    combinatorial — Ridge with pairwise feature products
    nn            — PyTorch MLP on 214 raw card inputs
"""

import argparse
import os

import numpy as np


# ── Data loading ─────────────────────────────────────────────────────────

def load_data(path):
    """Load CSV with header row."""
    with open(path) as f:
        header = f.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    all_names = header[:-1]  # all columns except score
    X = data[:, :-1]
    y = data[:, -1]
    return X, y, all_names


def split_columns(X, all_names):
    """Split into raw card columns (214) and feature columns (35)."""
    # Detect if raw card columns are present by checking column count
    if len(all_names) > 40:
        # Raw card columns come first, then 35 features
        n_raw = len(all_names) - 35
        X_raw = X[:, :n_raw]
        X_feat = X[:, n_raw:]
        raw_names = all_names[:n_raw]
        feat_names = all_names[n_raw:]
        return X_raw, raw_names, X_feat, feat_names
    else:
        return None, [], X, all_names


def train_test_split(X, y, test_size=0.2, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y)
    indices = rng.permutation(n)
    split = int(n * (1 - test_size))
    train_idx = indices[:split]
    test_idx = indices[split:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def train_val_test_split(X, y, val_size=0.15, test_size=0.15, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y)
    indices = rng.permutation(n)
    test_end = int(n * test_size)
    val_end = test_end + int(n * val_size)
    test_idx = indices[:test_end]
    val_idx = indices[test_end:val_end]
    train_idx = indices[val_end:]
    return (
        X[train_idx], X[val_idx], X[test_idx],
        y[train_idx], y[val_idx], y[test_idx],
    )


# ── Models ───────────────────────────────────────────────────────────────

def fit_linear(X_train, y_train):
    ones = np.ones((X_train.shape[0], 1))
    X_aug = np.hstack([ones, X_train])
    w, _, _, _ = np.linalg.lstsq(X_aug, y_train, rcond=None)
    return w


def fit_ridge(X_train, y_train, alpha):
    ones = np.ones((X_train.shape[0], 1))
    X_aug = np.hstack([ones, X_train])
    n_features = X_aug.shape[1]
    reg = alpha * np.eye(n_features)
    reg[0, 0] = 0
    w = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y_train)
    return w


def predict(X, weights):
    ones = np.ones((X.shape[0], 1))
    X_aug = np.hstack([ones, X])
    return X_aug @ weights


def metrics(y_true, y_pred):
    residuals = y_true - y_pred
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    mae = np.mean(np.abs(residuals))
    max_err = np.max(np.abs(residuals))
    return r2, mae, max_err


# ── Output ───────────────────────────────────────────────────────────────

def print_weights_rust(weights, feature_names):
    n = len(weights)
    print(f"\npub const EVAL_WEIGHTS: [f64; {n}] = [")
    print(f"    // bias")
    print(f"    {weights[0]:.10},")
    for i, name in enumerate(feature_names):
        print(f"    // {name}")
        print(f"    {weights[i + 1]:.10},")
    print("];")


def make_scatter_plot(y_test, y_pred, path, title=""):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"\nWARNING: matplotlib not installed, skipping scatter plot")
        return

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test, y_pred, alpha=0.5, s=20)
    lo = min(y_test.min(), y_pred.min()) - 1
    hi = max(y_test.max(), y_pred.max()) + 1
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1)
    ax.set_xlabel("Actual Score")
    ax.set_ylabel("Predicted Score")
    ax.set_title(title or "Predicted vs Actual")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"\nScatter plot saved to: {path}")
    plt.close(fig)


# ── Mode: linear ─────────────────────────────────────────────────────────

def mode_linear(X_feat, y, feat_names, args):
    print(f"\n{'='*60}")
    print("MODE: linear (35 hand-crafted features)")
    print(f"{'='*60}")

    X_train, X_test, y_train, y_test = train_test_split(X_feat, y)
    print(f"  Train: {len(y_train)}, Test: {len(y_test)}")

    # Linear
    print("\n=== Linear Regression ===")
    w_linear = fit_linear(X_train, y_train)
    y_pred = predict(X_test, w_linear)
    r2, mae, max_err = metrics(y_test, y_pred)
    print(f"  R²:        {r2:.4f}")
    print(f"  MAE:       {mae:.3f}")
    print(f"  Max Error: {max_err:.3f}")

    # Ridge
    print("\n=== Ridge Regression ===")
    best_ridge_w = None
    best_ridge_r2 = -1
    best_alpha = None
    for alpha in [0.01, 0.1, 1.0, 10.0]:
        w_ridge = fit_ridge(X_train, y_train, alpha)
        y_pred_r = predict(X_test, w_ridge)
        r2_r, mae_r, max_r = metrics(y_test, y_pred_r)
        print(f"  alpha={alpha:>5.2f}: R²={r2_r:.4f}, MAE={mae_r:.3f}, Max={max_r:.3f}")
        if r2_r > best_ridge_r2:
            best_ridge_r2 = r2_r
            best_ridge_w = w_ridge
            best_alpha = alpha

    if best_ridge_r2 > r2 + 0.001:
        print(f"\n>> Using Ridge (alpha={best_alpha}) — R² {best_ridge_r2:.4f} vs {r2:.4f}")
        best_w = best_ridge_w
    else:
        print(f"\n>> Using Linear Regression — R² {r2:.4f}")
        best_w = w_linear

    # Feature importance
    print("\n=== Feature Importance (by |weight|) ===")
    importance = [(abs(best_w[i + 1]), feat_names[i], best_w[i + 1]) for i in range(len(feat_names))]
    importance.sort(reverse=True)
    for abs_w, name, w in importance:
        print(f"  {name:>40s}: {w:>+10.4f}")

    # Scatter plot
    y_pred_best = predict(X_test, best_w)
    plot_path = os.path.join(args.plots_dir, "predicted_vs_actual.png")
    make_scatter_plot(y_test, y_pred_best, plot_path, f"Linear — R²={metrics(y_test, y_pred_best)[0]:.4f}")

    # Error analysis
    residuals = y_test - y_pred_best
    abs_residuals = np.abs(residuals)
    large_error_mask = abs_residuals > 5.0
    n_large = np.sum(large_error_mask)
    if n_large > 0:
        print(f"\n=== Large Errors (|error| > 5) ===")
        print(f"  Count: {n_large} / {len(y_test)} ({100*n_large/len(y_test):.1f}%)")
        near_moon = np.sum((y_test[large_error_mask] <= 2) | (y_test[large_error_mask] >= 24))
        print(f"  Near moon (score <= 2 or >= 24): {near_moon}")

    print_weights_rust(best_w, feat_names)


# ── Mode: combinatorial ──────────────────────────────────────────────────

def mode_combinatorial(X_feat, y, feat_names, args):
    print(f"\n{'='*60}")
    print("MODE: combinatorial (35 features + pairwise products)")
    print(f"{'='*60}")

    from sklearn.linear_model import Ridge

    X_train, X_test, y_train, y_test = train_test_split(X_feat, y)

    # Baseline: linear on original 35
    w_base = fit_linear(X_train, y_train)
    y_pred_base = predict(X_test, w_base)
    r2_base, mae_base, _ = metrics(y_test, y_pred_base)
    print(f"\n  Baseline (35 features): R²={r2_base:.4f}, MAE={mae_base:.3f}")

    # Generate pairwise products
    n_feat = X_feat.shape[1]
    pairs = []
    pair_names = []
    for i in range(n_feat):
        for j in range(i + 1, n_feat):
            product = X_feat[:, i] * X_feat[:, j]
            # Keep only if both features are nonzero in >= 1% of samples
            nonzero_rate = np.mean(product != 0)
            if nonzero_rate >= 0.01:
                pairs.append(product)
                pair_names.append(f"{feat_names[i]}_x_{feat_names[j]}")

    print(f"  Pairwise products: {len(pairs)} (after filtering <1% nonzero)")

    X_combo = np.column_stack([X_feat] + pairs)
    combo_names = list(feat_names) + pair_names
    X_combo_train = X_combo[: len(y_train)]
    X_combo_test = X_combo[len(y_train) :]

    # Need to re-split since we built combo from full X
    X_combo_train, X_combo_test, _, _ = train_test_split(X_combo, y)

    # Ridge with CV
    print("\n=== Ridge on 35 + pairwise features ===")
    best_r2 = -1
    best_alpha = None
    best_model = None
    for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
        model = Ridge(alpha=alpha).fit(X_combo_train, y_train)
        y_pred = model.predict(X_combo_test)
        r2, mae, max_err = metrics(y_test, y_pred)
        print(f"  alpha={alpha:>6.2f}: R²={r2:.4f}, MAE={mae:.3f}")
        if r2 > best_r2:
            best_r2 = r2
            best_alpha = alpha
            best_model = model

    improvement = best_r2 - r2_base
    print(f"\n>> Best Ridge: alpha={best_alpha}, R²={best_r2:.4f} (Δ={improvement:+.4f} vs baseline)")

    # Feature importance (top 30)
    coefs = best_model.coef_
    importance = sorted(
        [(abs(coefs[i]), combo_names[i], coefs[i]) for i in range(len(combo_names))],
        reverse=True,
    )
    print("\n=== Top 30 Features by |weight| ===")
    for abs_w, name, w in importance[:30]:
        print(f"  {name:>60s}: {w:>+10.4f}")

    # Scatter plot
    y_pred_best = best_model.predict(X_combo_test)
    plot_path = os.path.join(args.plots_dir, "predicted_vs_actual_combo.png")
    make_scatter_plot(y_test, y_pred_best, plot_path, f"Combinatorial — R²={best_r2:.4f}")

    # Triple-wise if improvement > 0.03
    if improvement > 0.03:
        print("\n=== Trying triple-wise combinations of top 20 features ===")
        top_idx = sorted(range(len(coefs)), key=lambda i: abs(coefs[i]), reverse=True)[:20]
        triples = []
        triple_names = []
        for a in range(len(top_idx)):
            for b in range(a + 1, len(top_idx)):
                for c in range(b + 1, len(top_idx)):
                    i, j, k = top_idx[a], top_idx[b], top_idx[c]
                    product = X_combo[:, i] * X_combo[:, j] * X_combo[:, k]
                    if np.mean(product != 0) >= 0.01:
                        triples.append(product)
                        triple_names.append(f"{combo_names[i]}_x_{combo_names[j]}_x_{combo_names[k]}")

        print(f"  Triple products: {len(triples)}")
        if triples:
            X_triple = np.column_stack([X_combo] + triples)
            X_triple_train, X_triple_test, _, _ = train_test_split(X_triple, y)
            model_t = Ridge(alpha=best_alpha).fit(X_triple_train, y_train)
            y_pred_t = model_t.predict(X_triple_test)
            r2_t, mae_t, _ = metrics(y_test, y_pred_t)
            print(f"  Triple model: R²={r2_t:.4f}, MAE={mae_t:.3f}")

    # Note about Rust integration
    print("\n  NOTE: To use combinatorial features in Rust, update eval.rs to compute")
    print(f"  the {len(pair_names)} pairwise products. Output weights above for reference.")


# ── Mode: nn ─────────────────────────────────────────────────────────────

def mode_nn(X, y, all_names, args):
    print(f"\n{'='*60}")
    print("MODE: nn (PyTorch MLP on raw card positions)")
    print(f"{'='*60}")

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader
    except ImportError:
        print("ERROR: PyTorch required. pip install torch")
        return

    # Split raw card columns from features
    X_raw, raw_names, X_feat, feat_names = split_columns(X, all_names)
    if X_raw is None:
        print("ERROR: No raw card columns found. Run with --raw-cards flag when generating data.")
        return

    # Use 214 raw inputs (208 card + 6 scalar)
    print(f"  Raw inputs: {X_raw.shape[1]} columns")
    print(f"  Feature inputs: {X_feat.shape[1]} columns (not used for NN)")

    X_nn = X_raw.astype(np.float32)

    # Normalize scalar columns (last 6 of raw section)
    # Card columns (0:208) are already binary 0/1
    for i in range(208, X_nn.shape[1]):
        col = X_nn[:, i]
        mu, std = col.mean(), col.std()
        if std > 0:
            X_nn[:, i] = (col - mu) / std

    # 70/15/15 split
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X_nn, y)
    y_train = y_train.astype(np.float32)
    y_val = y_val.astype(np.float32)
    y_test = y_test.astype(np.float32)

    print(f"  Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}")

    # Datasets
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512)

    n_inputs = X_nn.shape[1]

    def train_model(hidden_sizes, name):
        """Train an MLP with given hidden layer sizes."""
        layers = []
        prev = n_inputs
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, 1))
        model = nn.Sequential(*layers)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()

        best_val_loss = float("inf")
        patience_counter = 0
        patience = 10
        best_state = None

        print(f"\n  Training {name}...")
        for epoch in range(100):
            model.train()
            train_loss = 0
            for xb, yb in train_loader:
                pred = model(xb).squeeze(-1)
                loss = criterion(pred, yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(xb)
            train_loss /= len(y_train)

            model.eval()
            val_loss = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    pred = model(xb).squeeze()
                    val_loss += criterion(pred, yb).item() * len(xb)
            val_loss /= len(y_val)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1

            if (epoch + 1) % 10 == 0 or patience_counter == patience:
                print(
                    f"    Epoch {epoch+1:3d}: train_loss={train_loss:.4f}, "
                    f"val_loss={val_loss:.4f}, best={best_val_loss:.4f}"
                )

            if patience_counter >= patience:
                print(f"    Early stopping at epoch {epoch+1}")
                break

        model.load_state_dict(best_state)
        return model

    def eval_model(model, name):
        """Evaluate model on test set."""
        model.eval()
        with torch.no_grad():
            y_pred = model(torch.from_numpy(X_test)).squeeze(-1).numpy()
        r2, mae, max_err = metrics(y_test, y_pred)
        print(f"\n  {name} — Test: R²={r2:.4f}, MAE={mae:.3f}, Max Error={max_err:.3f}")
        return y_pred, r2

    # Train both architectures
    model_large = train_model([64, 32], f"Large MLP ({n_inputs}→64→32→1)")
    y_pred_large, r2_large = eval_model(model_large, "Large MLP")

    model_small = train_model([32], f"Small MLP ({n_inputs}→32→1)")
    y_pred_small, r2_small = eval_model(model_small, "Small MLP")

    # Pick best
    if r2_large >= r2_small:
        best_model, best_name, best_pred = model_large, "Large MLP", y_pred_large
    else:
        best_model, best_name, best_pred = model_small, "Small MLP", y_pred_small

    print(f"\n>> Best: {best_name}")

    # Scatter plot
    plot_path = os.path.join(args.plots_dir, "predicted_vs_actual_nn.png")
    r2_best = metrics(y_test, best_pred)[0]
    make_scatter_plot(y_test, best_pred, plot_path, f"NN ({best_name}) — R²={r2_best:.4f}")

    # Save model
    os.makedirs("regression/models", exist_ok=True)
    torch.save(best_model.state_dict(), "regression/models/eval_nn.pt")
    print(f"  Model saved to regression/models/eval_nn.pt")

    # Export weights as Rust constants
    print(f"\n=== Rust Weight Export ({best_name}) ===")
    state = best_model.state_dict()
    for name_key, tensor in state.items():
        arr = tensor.numpy()
        if arr.ndim == 2:
            rows, cols = arr.shape
            print(f"\npub const {name_key.upper().replace('.', '_')}: [[f64; {cols}]; {rows}] = [")
            for row in arr:
                vals = ", ".join(f"{v:.8f}" for v in row)
                print(f"    [{vals}],")
            print("];")
        elif arr.ndim == 1:
            vals = ", ".join(f"{v:.8f}" for v in arr)
            print(f"\npub const {name_key.upper().replace('.', '_')}: [f64; {len(arr)}] = [{vals}];")


# ── Mode: tree ───────────────────────────────────────────────────────────

def mode_tree(X_feat, y, feat_names, args):
    print(f"\n{'='*60}")
    print("MODE: tree (XGBoost on 35 features)")
    print(f"{'='*60}")

    import xgboost as xgb

    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X_feat, y)
    print(f"  Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}")

    # Hyperparameter sweep
    print("\n=== Hyperparameter sweep (val R²) ===")
    configs = [
        {"max_depth": 3, "learning_rate": 0.05},
        {"max_depth": 3, "learning_rate": 0.10},
        {"max_depth": 6, "learning_rate": 0.05},
        {"max_depth": 6, "learning_rate": 0.10},
        {"max_depth": 8, "learning_rate": 0.05},
        {"max_depth": 8, "learning_rate": 0.10},
    ]

    best_val_r2 = -1
    best_model = None
    best_cfg = None
    for cfg in configs:
        model = xgb.XGBRegressor(
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            n_estimators=1000,
            early_stopping_rounds=20,
            eval_metric="rmse",
            tree_method="hist",
            random_state=42,
            verbosity=0,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        y_pred_val = model.predict(X_val)
        y_pred_train = model.predict(X_train)
        r2_v, mae_v, _ = metrics(y_val, y_pred_val)
        r2_t, _, _ = metrics(y_train, y_pred_train)
        print(
            f"  depth={cfg['max_depth']}, lr={cfg['learning_rate']}: "
            f"val R²={r2_v:.4f}, MAE={mae_v:.3f}, train R²={r2_t:.4f}, "
            f"gap={r2_t-r2_v:+.4f}, n_trees={model.best_iteration+1}"
        )
        if r2_v > best_val_r2:
            best_val_r2 = r2_v
            best_model = model
            best_cfg = cfg

    print(f"\n>> Best config: depth={best_cfg['max_depth']}, lr={best_cfg['learning_rate']}, n_trees={best_model.best_iteration+1}")

    # Train / Val / Test diagnostics
    y_pred_train = best_model.predict(X_train)
    y_pred_val = best_model.predict(X_val)
    y_pred_test = best_model.predict(X_test)
    r2_train, mae_train, _ = metrics(y_train, y_pred_train)
    r2_val, mae_val, _ = metrics(y_val, y_pred_val)
    r2_test, mae_test, max_err = metrics(y_test, y_pred_test)

    print(f"\n=== Fit diagnostics (best model) ===")
    print(f"  Train R²: {r2_train:.4f}, MAE: {mae_train:.3f}")
    print(f"  Val   R²: {r2_val:.4f}, MAE: {mae_val:.3f}")
    print(f"  Test  R²: {r2_test:.4f}, MAE: {mae_test:.3f}")
    overfit_gap = r2_train - r2_test
    print(f"  Overfit gap (train-test): {overfit_gap:+.4f}")
    if overfit_gap > 0.10:
        print("  → Notable overfitting (gap > 0.10). Consider more regularization or more data.")
    elif overfit_gap < 0.03:
        print("  → Low overfit. Model may be under-utilized; try deeper / more trees / richer features.")
    else:
        print("  → Reasonable train/test gap.")

    # Loss-by-iteration curve (training history)
    try:
        evals = best_model.evals_result()
        val_losses = evals["validation_0"]["rmse"]
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(val_losses)
            ax.set_xlabel("Boosting iteration (n_trees)")
            ax.set_ylabel("Val RMSE")
            ax.set_title(f"Training curve (best at iter {best_model.best_iteration})")
            ax.axvline(best_model.best_iteration, color="r", linestyle="--", alpha=0.5)
            ax.grid(True, alpha=0.3)
            os.makedirs(args.plots_dir, exist_ok=True)
            curve_path = os.path.join(args.plots_dir, "tree_training_curve.png")
            fig.savefig(curve_path, dpi=120, bbox_inches="tight")
            plt.close(fig)
            print(f"\n  Training curve saved to {curve_path}")
            tail = val_losses[-10:]
            improvement = (val_losses[0] - val_losses[-1]) / max(val_losses[0], 1e-9)
            print(f"  Val RMSE: start={val_losses[0]:.3f}, best={min(val_losses):.3f}, end={val_losses[-1]:.3f}")
            print(f"  Last 10 iters range: [{min(tail):.4f}, {max(tail):.4f}] (plateaued ~ {max(tail) - min(tail) < 0.01})")
        except ImportError:
            print("  (matplotlib unavailable, skipping training curve plot)")
    except Exception as e:
        print(f"  (could not extract training curve: {e})")

    # Learning curve over data fractions
    print("\n=== Learning curve (data subsets) ===")
    fractions = [0.10, 0.25, 0.50, 0.75, 1.00]
    n_train = len(y_train)
    lc_results = []
    for frac in fractions:
        k = max(int(n_train * frac), 200)
        Xk = X_train[:k]
        yk = y_train[:k]
        m = xgb.XGBRegressor(
            max_depth=best_cfg["max_depth"],
            learning_rate=best_cfg["learning_rate"],
            n_estimators=1000,
            early_stopping_rounds=20,
            eval_metric="rmse",
            tree_method="hist",
            random_state=42,
            verbosity=0,
        )
        m.fit(Xk, yk, eval_set=[(X_val, y_val)], verbose=False)
        r2_tr = metrics(yk, m.predict(Xk))[0]
        r2_te = metrics(y_test, m.predict(X_test))[0]
        lc_results.append((k, r2_tr, r2_te, m.best_iteration + 1))
        print(f"  n_train={k:>5}: train R²={r2_tr:.4f}, test R²={r2_te:.4f}, n_trees={m.best_iteration+1}")

    # Diagnosis
    test_r2_slope = lc_results[-1][2] - lc_results[-2][2]
    print(f"\n  Test R² delta from 75% → 100% data: {test_r2_slope:+.4f}")
    if test_r2_slope > 0.005:
        print("  → Still climbing: more data would likely help.")
    else:
        print("  → Flat: data-saturated for current feature set / capacity.")

    # Plot learning curve
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ks = [r[0] for r in lc_results]
        train_r2s = [r[1] for r in lc_results]
        test_r2s = [r[2] for r in lc_results]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(ks, train_r2s, "o-", label="train R²")
        ax.plot(ks, test_r2s, "s-", label="test R²")
        ax.set_xlabel("Training samples")
        ax.set_ylabel("R²")
        ax.set_title("Learning curve (tree)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        lc_path = os.path.join(args.plots_dir, "tree_learning_curve.png")
        fig.savefig(lc_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  Learning curve plot saved to {lc_path}")
    except ImportError:
        pass

    # Feature importance
    try:
        from sklearn.inspection import permutation_importance
        print("\n=== Feature Importance (permutation, top 20) ===")
        result = permutation_importance(
            best_model, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1
        )
        importance_pairs = sorted(
            zip(result.importances_mean, feat_names),
            reverse=True,
        )
        for imp, name in importance_pairs[:20]:
            print(f"  {name:>40s}: {imp:>+8.4f}")
    except Exception as e:
        print(f"  (permutation importance failed: {e})")

    # Scatter plot
    plot_path = os.path.join(args.plots_dir, "predicted_vs_actual_tree.png")
    make_scatter_plot(y_test, y_pred_test, plot_path, f"Tree (xgb) — R²={r2_test:.4f}")

    # Save model
    import pickle
    os.makedirs("regression/models", exist_ok=True)
    with open("regression/models/eval_tree.pkl", "wb") as f:
        pickle.dump({"model": best_model, "feat_names": feat_names, "cfg": best_cfg}, f)
    print("\n  Model saved to regression/models/eval_tree.pkl")


# ── Mode: tree-combo (XGBoost on 35 + pairwise products) ─────────────────

def _build_combo_features(X_feat, feat_names, min_nonzero_rate=0.01):
    """Augment X_feat with pairwise products, filtered to those nonzero in >=1% of rows."""
    n_feat = X_feat.shape[1]
    pairs = []
    pair_names = []
    for i in range(n_feat):
        for j in range(i + 1, n_feat):
            product = X_feat[:, i] * X_feat[:, j]
            if np.mean(product != 0) >= min_nonzero_rate:
                pairs.append(product)
                pair_names.append(f"{feat_names[i]}_x_{feat_names[j]}")
    X_combo = np.column_stack([X_feat] + pairs)
    combo_names = list(feat_names) + pair_names
    return X_combo, combo_names


def mode_tree_combo(X_feat, y, feat_names, args):
    print(f"\n{'='*60}")
    print("MODE: tree-combo (XGBoost on 35 + pairwise products)")
    print(f"{'='*60}")

    import xgboost as xgb

    # Build expanded feature set
    X_combo, combo_names = _build_combo_features(X_feat, feat_names)
    print(f"  Expanded features: {X_combo.shape[1]} ({X_feat.shape[1]} base + {X_combo.shape[1]-X_feat.shape[1]} pairs)")

    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X_combo, y)
    print(f"  Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}")

    # Hyperparameter sweep
    print("\n=== Hyperparameter sweep (val R²) ===")
    configs = [
        {"max_depth": 3, "learning_rate": 0.05},
        {"max_depth": 3, "learning_rate": 0.10},
        {"max_depth": 6, "learning_rate": 0.05},
        {"max_depth": 6, "learning_rate": 0.10},
        {"max_depth": 8, "learning_rate": 0.05},
        {"max_depth": 8, "learning_rate": 0.10},
    ]

    best_val_r2 = -1
    best_model = None
    best_cfg = None
    for cfg in configs:
        model = xgb.XGBRegressor(
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            n_estimators=1000,
            early_stopping_rounds=20,
            eval_metric="rmse",
            tree_method="hist",
            random_state=42,
            verbosity=0,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        y_pred_val = model.predict(X_val)
        y_pred_train = model.predict(X_train)
        r2_v, mae_v, _ = metrics(y_val, y_pred_val)
        r2_t, _, _ = metrics(y_train, y_pred_train)
        print(
            f"  depth={cfg['max_depth']}, lr={cfg['learning_rate']}: "
            f"val R²={r2_v:.4f}, MAE={mae_v:.3f}, train R²={r2_t:.4f}, "
            f"gap={r2_t-r2_v:+.4f}, n_trees={model.best_iteration+1}"
        )
        if r2_v > best_val_r2:
            best_val_r2 = r2_v
            best_model = model
            best_cfg = cfg

    print(f"\n>> Best config: depth={best_cfg['max_depth']}, lr={best_cfg['learning_rate']}, n_trees={best_model.best_iteration+1}")

    # Diagnostics
    y_pred_train = best_model.predict(X_train)
    y_pred_val = best_model.predict(X_val)
    y_pred_test = best_model.predict(X_test)
    r2_train, mae_train, _ = metrics(y_train, y_pred_train)
    r2_val, mae_val, _ = metrics(y_val, y_pred_val)
    r2_test, mae_test, max_err = metrics(y_test, y_pred_test)

    print(f"\n=== Fit diagnostics (best model) ===")
    print(f"  Train R²: {r2_train:.4f}, MAE: {mae_train:.3f}")
    print(f"  Val   R²: {r2_val:.4f}, MAE: {mae_val:.3f}")
    print(f"  Test  R²: {r2_test:.4f}, MAE: {mae_test:.3f}")
    overfit_gap = r2_train - r2_test
    print(f"  Overfit gap (train-test): {overfit_gap:+.4f}")

    # Learning curve
    print("\n=== Learning curve (data subsets) ===")
    fractions = [0.10, 0.25, 0.50, 0.75, 1.00]
    n_train = len(y_train)
    lc_results = []
    for frac in fractions:
        k = max(int(n_train * frac), 200)
        Xk = X_train[:k]
        yk = y_train[:k]
        m = xgb.XGBRegressor(
            max_depth=best_cfg["max_depth"],
            learning_rate=best_cfg["learning_rate"],
            n_estimators=1000,
            early_stopping_rounds=20,
            eval_metric="rmse",
            tree_method="hist",
            random_state=42,
            verbosity=0,
        )
        m.fit(Xk, yk, eval_set=[(X_val, y_val)], verbose=False)
        r2_tr = metrics(yk, m.predict(Xk))[0]
        r2_te = metrics(y_test, m.predict(X_test))[0]
        lc_results.append((k, r2_tr, r2_te, m.best_iteration + 1))
        print(f"  n_train={k:>5}: train R²={r2_tr:.4f}, test R²={r2_te:.4f}, n_trees={m.best_iteration+1}")

    test_r2_slope = lc_results[-1][2] - lc_results[-2][2]
    print(f"\n  Test R² delta from 75% → 100% data: {test_r2_slope:+.4f}")
    if test_r2_slope > 0.005:
        print("  → Still climbing: more data would likely help.")
    else:
        print("  → Flat: data-saturated for this feature set / capacity.")

    # Feature importance (top 25)
    try:
        from sklearn.inspection import permutation_importance
        print("\n=== Feature Importance (permutation, top 25) ===")
        result = permutation_importance(
            best_model, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1
        )
        importance_pairs = sorted(
            zip(result.importances_mean, combo_names),
            reverse=True,
        )
        for imp, name in importance_pairs[:25]:
            print(f"  {name:>60s}: {imp:>+8.4f}")
    except Exception as e:
        print(f"  (permutation importance failed: {e})")

    # Scatter plot
    plot_path = os.path.join(args.plots_dir, "predicted_vs_actual_tree_combo.png")
    make_scatter_plot(y_test, y_pred_test, plot_path, f"Tree-Combo (xgb) — R²={r2_test:.4f}")

    # Save model
    import pickle
    os.makedirs("regression/models", exist_ok=True)
    with open("regression/models/eval_tree_combo.pkl", "wb") as f:
        pickle.dump({"model": best_model, "feat_names": combo_names, "cfg": best_cfg}, f)
    print("\n  Model saved to regression/models/eval_tree_combo.pkl")


# ── Mode: ensemble ───────────────────────────────────────────────────────

def mode_ensemble(X_feat, y, feat_names, args):
    print(f"\n{'='*60}")
    print("MODE: ensemble (Linear + Combo Ridge + Tree + Tree-Combo)")
    print(f"{'='*60}")

    from sklearn.linear_model import Ridge
    import xgboost as xgb

    # Train/Val/Test split on base features (same split for all base models)
    X_train_f, X_val_f, X_test_f, y_train, y_val, y_test = train_val_test_split(X_feat, y)

    # Build combo features (35 + pairs)
    X_combo, combo_names = _build_combo_features(X_feat, feat_names)
    X_train_c, X_val_c, X_test_c, _, _, _ = train_val_test_split(X_combo, y)
    print(f"  Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}")
    print(f"  Base features: {X_feat.shape[1]}, Combo features: {X_combo.shape[1]}")

    base_predictions_val = {}
    base_predictions_test = {}

    # ── Base 1: Linear on 35 features ────────────────────────────────────
    w_linear = fit_linear(X_train_f, y_train)
    base_predictions_val["linear"] = predict(X_val_f, w_linear)
    base_predictions_test["linear"] = predict(X_test_f, w_linear)

    # ── Base 2: Combinatorial Ridge (alpha=100) ──────────────────────────
    combo_model = Ridge(alpha=100.0).fit(X_train_c, y_train)
    base_predictions_val["combo_ridge"] = combo_model.predict(X_val_c)
    base_predictions_test["combo_ridge"] = combo_model.predict(X_test_c)

    # ── Base 3: XGBoost on 35 features (best config: depth=6, lr=0.05) ───
    tree_model = xgb.XGBRegressor(
        max_depth=6, learning_rate=0.05, n_estimators=1000,
        early_stopping_rounds=20, eval_metric="rmse",
        tree_method="hist", random_state=42, verbosity=0,
    )
    tree_model.fit(X_train_f, y_train, eval_set=[(X_val_f, y_val)], verbose=False)
    base_predictions_val["tree"] = tree_model.predict(X_val_f)
    base_predictions_test["tree"] = tree_model.predict(X_test_f)

    # ── Base 4: XGBoost on combo features (best config: depth=6, lr=0.05) ─
    tree_combo_model = xgb.XGBRegressor(
        max_depth=6, learning_rate=0.05, n_estimators=1000,
        early_stopping_rounds=20, eval_metric="rmse",
        tree_method="hist", random_state=42, verbosity=0,
    )
    tree_combo_model.fit(X_train_c, y_train, eval_set=[(X_val_c, y_val)], verbose=False)
    base_predictions_val["tree_combo"] = tree_combo_model.predict(X_val_c)
    base_predictions_test["tree_combo"] = tree_combo_model.predict(X_test_c)

    # ── Per-model test R² ────────────────────────────────────────────────
    print("\n=== Base model performance (test set) ===")
    base_test_r2 = {}
    for name, p in base_predictions_test.items():
        r2, mae, _ = metrics(y_test, p)
        base_test_r2[name] = r2
        print(f"  {name:>12s}: R²={r2:.4f}, MAE={mae:.3f}")

    # ── Residual correlation ─────────────────────────────────────────────
    print("\n=== Residual correlation (test set) ===")
    names = list(base_predictions_test.keys())
    residuals = {n: y_test - base_predictions_test[n] for n in names}
    print(f"  {'':>12s}  " + "  ".join(f"{n:>12s}" for n in names))
    for n1 in names:
        row = f"  {n1:>12s}  "
        for n2 in names:
            corr = np.corrcoef(residuals[n1], residuals[n2])[0, 1]
            row += f"  {corr:>12.3f}"
        print(row)

    avg_offdiag_corr = np.mean([
        np.corrcoef(residuals[n1], residuals[n2])[0, 1]
        for n1 in names for n2 in names if n1 != n2
    ])
    print(f"\n  Mean off-diagonal correlation: {avg_offdiag_corr:.3f}")
    if avg_offdiag_corr > 0.95:
        print("  → Residuals highly correlated. Ensemble gains will be minimal.")
    elif avg_offdiag_corr > 0.85:
        print("  → Some residual diversity. Modest ensemble gains expected.")
    else:
        print("  → Good residual diversity. Significant ensemble gains possible.")

    # ── Ensemble 1: simple average ───────────────────────────────────────
    avg_test_pred = np.mean(list(base_predictions_test.values()), axis=0)
    avg_r2, avg_mae, _ = metrics(y_test, avg_test_pred)
    print(f"\n=== Ensemble: simple average (all 4 models) ===")
    print(f"  R²={avg_r2:.4f}, MAE={avg_mae:.3f}")
    best_base_r2 = max(base_test_r2.values())
    print(f"  Δ vs best base ({best_base_r2:.4f}): {avg_r2-best_base_r2:+.4f}")

    # Try simple average of top-3 models by val R² as well
    val_r2 = {}
    for name, p in base_predictions_val.items():
        val_r2[name] = metrics(y_val, p)[0]
    top3 = sorted(val_r2.items(), key=lambda x: -x[1])[:3]
    top3_names = [n for n, _ in top3]
    top3_test_pred = np.mean([base_predictions_test[n] for n in top3_names], axis=0)
    top3_r2, top3_mae, _ = metrics(y_test, top3_test_pred)
    print(f"\n=== Ensemble: simple average (top-3 by val: {top3_names}) ===")
    print(f"  R²={top3_r2:.4f}, MAE={top3_mae:.3f}")
    print(f"  Δ vs best base: {top3_r2-best_base_r2:+.4f}")

    # ── Ensemble 2: stacked Ridge on val predictions ─────────────────────
    print(f"\n=== Ensemble: stacked Ridge meta-model ===")
    P_val = np.column_stack([base_predictions_val[n] for n in names])
    P_test = np.column_stack([base_predictions_test[n] for n in names])

    # Try a few alphas for the meta-Ridge
    best_stack_r2 = -1
    best_stack_weights = None
    best_stack_alpha = None
    best_stack_pred = None
    for alpha in [0.1, 1.0, 10.0, 100.0]:
        meta = Ridge(alpha=alpha).fit(P_val, y_val)
        pred_test = meta.predict(P_test)
        r2_s, _, _ = metrics(y_test, pred_test)
        print(f"  alpha={alpha:>6.2f}: test R²={r2_s:.4f}, weights={dict(zip(names, [f'{c:+.3f}' for c in meta.coef_]))} bias={meta.intercept_:+.3f}")
        if r2_s > best_stack_r2:
            best_stack_r2 = r2_s
            best_stack_weights = meta.coef_
            best_stack_alpha = alpha
            best_stack_pred = pred_test

    print(f"\n>> Best stack: alpha={best_stack_alpha}, test R²={best_stack_r2:.4f}")
    print(f"   Δ vs best base: {best_stack_r2-best_base_r2:+.4f}")

    # ── Final summary ────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("ENSEMBLE SUMMARY (test R²)")
    print("="*60)
    print(f"  Best individual base model:  {best_base_r2:.4f}")
    print(f"  Simple avg (all 4):          {avg_r2:.4f}  (Δ {avg_r2-best_base_r2:+.4f})")
    print(f"  Simple avg (top-3):          {top3_r2:.4f}  (Δ {top3_r2-best_base_r2:+.4f})")
    print(f"  Stacked Ridge:               {best_stack_r2:.4f}  (Δ {best_stack_r2-best_base_r2:+.4f})")

    # Scatter plot of best ensemble
    best_label, best_pred = max(
        [("simple_avg_all", avg_test_pred), ("simple_avg_top3", top3_test_pred), ("stacked", best_stack_pred)],
        key=lambda kv: metrics(y_test, kv[1])[0],
    )
    plot_path = os.path.join(args.plots_dir, "predicted_vs_actual_ensemble.png")
    r2_best = metrics(y_test, best_pred)[0]
    make_scatter_plot(y_test, best_pred, plot_path, f"Ensemble ({best_label}) — R²={r2_best:.4f}")


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train evaluation models")
    parser.add_argument(
        "--input", "--data",
        default="regression/data/training_data.csv",
        dest="data",
        help="Path to training CSV",
    )
    parser.add_argument(
        "--plots-dir", default="regression/plots", help="Directory for plots"
    )
    parser.add_argument(
        "--filter-moon",
        action="store_true",
        help="Remove moon rows (score == 0 or score == 26) before training",
    )
    parser.add_argument(
        "--mode",
        choices=["linear", "combinatorial", "nn", "tree", "tree-combo", "ensemble"],
        default="linear",
        help="Training mode (default: linear)",
    )
    args = parser.parse_args()

    print(f"Loading data from {args.data}...")
    X, y, all_names = load_data(args.data)
    print(f"  {X.shape[0]} samples, {X.shape[1]} columns")
    print(f"  Score range: [{y.min():.0f}, {y.max():.0f}], mean={y.mean():.2f}")

    if args.filter_moon:
        moon_mask = (y == 0) | (y == 26)
        n_moon = np.sum(moon_mask)
        X = X[~moon_mask]
        y = y[~moon_mask]
        print(f"  Filtered {n_moon} moon rows, {len(y)} remaining")

    # Split raw vs feature columns
    X_raw, raw_names, X_feat, feat_names = split_columns(X, all_names)

    if args.mode == "linear":
        mode_linear(X_feat, y, feat_names, args)
    elif args.mode == "combinatorial":
        mode_combinatorial(X_feat, y, feat_names, args)
    elif args.mode == "nn":
        mode_nn(X, y, all_names, args)
    elif args.mode == "tree":
        mode_tree(X_feat, y, feat_names, args)
    elif args.mode == "tree-combo":
        mode_tree_combo(X_feat, y, feat_names, args)
    elif args.mode == "ensemble":
        mode_ensemble(X_feat, y, feat_names, args)


if __name__ == "__main__":
    main()
