"""Evaluate f_ZP regression with bootstrap uncertainty intervals and plot true vs predicted.

This diagnostic:
1. Performs out-of-fold cross-validation or held-out test evaluation.
2. Fits an ensemble of bootstrap resampled regressors on the training set.
3. Obtains the predictive distribution for each test star (mean/median, standard deviation sigma_fZP, and 68%/95% confidence intervals).
4. Plots:
   - Panel 1: True vs Predicted f_ZP scatter with error bars (sample subset) + 1:1 reference line.
   - Panel 2: Hexbin / 2D density of True vs Predicted with running median and confidence bands.
   - Panel 3: Prediction uncertainty (sigma_fZP) distribution vs predicted f_ZP.
   - Panel 4: Calibration of uncertainty (z-score distribution / normalized residual (pred - true)/sigma).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from .apogee_fzp import _training_data

DEFAULT_POLICIES = ("Limongi18_clamp", "Nomoto13_blend", "WW95_native")


def evaluate_bootstrap_oof(
    base: Path,
    policy: str,
    n_bootstrap: int = 30,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Compute out-of-fold predictions with bootstrap uncertainty estimates."""
    x, y = _training_data(base, policy)
    finite = np.isfinite(y)
    x, y = x[finite], y[finite]
    n = len(y)

    # Storage for out-of-fold bootstrap predictions: shape (n, n_bootstrap)
    oof_bootstraps = np.full((n, n_bootstrap), np.nan, dtype=np.float32)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)

    for fold, (train_idx, test_idx) in enumerate(kf.split(x)):
        x_tr, y_tr = x[train_idx], y[train_idx]
        x_te = x[test_idx]
        n_tr = len(train_idx)

        # Impute missing test values using training medians (consistent with pipeline)
        tr_medians = np.nanmedian(x_tr, axis=0)
        imputed_te = np.where(np.isfinite(x_te), x_te, tr_medians[None, :])

        for b in range(n_bootstrap):
            # Bootstrap resample the training set
            b_indices = rng.integers(0, n_tr, size=n_tr)
            x_b, y_b = x_tr[b_indices], y_tr[b_indices]
            
            # Impute bootstrap training sample
            b_medians = np.nanmedian(x_b, axis=0)
            imputed_b = np.where(np.isfinite(x_b), x_b, b_medians[None, :])

            reg = HistGradientBoostingRegressor(
                max_iter=150,
                max_depth=3,
                learning_rate=0.05,
                random_state=seed + b,
            )
            reg.fit(imputed_b, y_b)
            pred = np.clip(reg.predict(imputed_te), 0.0, 1.0)
            oof_bootstraps[test_idx, b] = pred

    pred_mean = np.mean(oof_bootstraps, axis=1)
    pred_median = np.median(oof_bootstraps, axis=1)
    pred_std = np.std(oof_bootstraps, axis=1, ddof=1)
    pred_p16 = np.percentile(oof_bootstraps, 16, axis=1)
    pred_p84 = np.percentile(oof_bootstraps, 84, axis=1)
    pred_p025 = np.percentile(oof_bootstraps, 2.5, axis=1)
    pred_p975 = np.percentile(oof_bootstraps, 97.5, axis=1)

    return {
        "true": y,
        "mean": pred_mean,
        "median": pred_median,
        "std": pred_std,
        "p16": pred_p16,
        "p84": pred_p84,
        "p025": pred_p025,
        "p975": pred_p975,
        "bootstraps": oof_bootstraps,
    }


def make_diagnostic_plot(
    results: dict[str, dict[str, np.ndarray]],
    outpath: Path,
) -> None:
    """Generate a multi-panel visual assessment plot of true vs predicted with uncertainties."""
    n_policies = len(results)
    fig, axes = plt.subplots(n_policies, 3, figsize=(18, 5.2 * n_policies), squeeze=False)

    for row, (policy, res) in enumerate(results.items()):
        y_true = res["true"]
        y_pred = res["median"]
        y_std = res["std"]
        y_p16 = res["p16"]
        y_p84 = res["p84"]

        # Calculate metrics
        mae = float(np.mean(np.abs(y_pred - y_true)))
        rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
        r2 = 1.0 - float(np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
        coverage_68 = float(np.mean((y_true >= y_p16) & (y_true <= y_p84)))

        # Panel 1: Hexbin 2D Density True vs Predicted with 1:1 and binned medians
        ax0 = axes[row, 0]
        hb = ax0.hexbin(y_true, y_pred, gridsize=45, cmap="viridis", mincnt=1, bins="log")
        ax0.plot([0, 1], [0, 1], "r--", lw=1.8, label="1:1 ideal line")

        # Running median and 68% band of predicted in true bins
        bins = np.linspace(0, 1, 15)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])
        b_med = []
        b_p16 = []
        b_p84 = []
        for i in range(len(bins) - 1):
            m = (y_true >= bins[i]) & (y_true < bins[i + 1])
            if m.any():
                b_med.append(np.median(y_pred[m]))
                b_p16.append(np.percentile(y_pred[m], 16))
                b_p84.append(np.percentile(y_pred[m], 84))
            else:
                b_med.append(np.nan)
                b_p16.append(np.nan)
                b_p84.append(np.nan)
        ax0.plot(bin_centers, b_med, "w-o", ms=4, lw=2, label="Binned median pred")
        ax0.fill_between(bin_centers, b_p16, b_p84, color="white", alpha=0.25, label="68% pred spread")

        cb = fig.colorbar(hb, ax=ax0, fraction=0.046, pad=0.04)
        cb.set_label("log10(count)", fontsize=8)
        ax0.set_xlim(-0.02, 1.02)
        ax0.set_ylim(-0.02, 1.02)
        ax0.set_xlabel("True $f_Z^P$", fontsize=10)
        ax0.set_ylabel("Predicted $f_Z^P$ (median)", fontsize=10)
        ax0.set_title(f"{policy}\nTrue vs Predicted Density (MAE={mae:.3f}, RMSE={rmse:.3f}, $R^2$={r2:.2f})", fontsize=10)
        ax0.grid(alpha=0.3)
        ax0.legend(loc="upper left", fontsize=8)

        # Panel 2: Sample with Individual Uncertainty Bars (sigma)
        ax1 = axes[row, 1]
        rng = np.random.default_rng(row)
        subset_idx = rng.choice(len(y_true), size=min(250, len(y_true)), replace=False)
        ax1.errorbar(
            y_true[subset_idx],
            y_pred[subset_idx],
            yerr=[y_pred[subset_idx] - y_p16[subset_idx], y_p84[subset_idx] - y_pred[subset_idx]],
            fmt="o",
            ms=3.5,
            color="tab:blue",
            ecolor="gray",
            elinewidth=0.8,
            capsize=1.5,
            alpha=0.65,
            label=f"250 random test stars (68% CI)",
        )
        ax1.plot([0, 1], [0, 1], "r--", lw=1.5, label="1:1 ideal line")
        ax1.set_xlim(-0.02, 1.02)
        ax1.set_ylim(-0.02, 1.02)
        ax1.set_xlabel("True $f_Z^P$", fontsize=10)
        ax1.set_ylabel("Predicted $f_Z^P$", fontsize=10)
        ax1.set_title(f"Predicted $f_Z^P$ with Bootstrap 68% CIs (Empirical 68% Cov: {coverage_68*100:.1f}%)", fontsize=10)
        ax1.grid(alpha=0.3)
        ax1.legend(loc="upper left", fontsize=8)

        # Panel 3: Uncertainty (std / sigma) vs True f_ZP
        ax2 = axes[row, 2]
        sc = ax2.scatter(y_pred, y_std, c=y_true, cmap="coolwarm", s=10, alpha=0.3)
        cb2 = fig.colorbar(sc, ax=ax2, fraction=0.046, pad=0.04)
        cb2.set_label("True $f_Z^P$", fontsize=8)
        ax2.set_xlabel("Predicted $f_Z^P$", fontsize=10)
        ax2.set_ylabel(r"Uncertainty $\sigma_{f_Z^P}$ (Bootstrap Std Dev)", fontsize=10)
        ax2.set_title(r"Prediction Uncertainty $\sigma_{f_Z^P}$ vs Predicted Value", fontsize=10)
        ax2.set_xlim(-0.02, 1.02)
        ax2.grid(alpha=0.3)

    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run(
    base: str | Path = "src/potluck/tests/v20",
    outdir: str | Path = "src/potluck/tests/v20/processed/fzp_bootstrap",
    policies: tuple[str, ...] = DEFAULT_POLICIES,
    n_bootstrap: int = 30,
) -> dict[str, Any]:
    base = Path(base)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    results = {}
    summary = {}

    for policy in policies:
        print(f"Running bootstrap evaluation for policy: {policy} (B={n_bootstrap})...", flush=True)
        res = evaluate_bootstrap_oof(base, policy, n_bootstrap=n_bootstrap)
        results[policy] = res

        y_true = res["true"]
        y_pred = res["median"]
        y_std = res["std"]
        y_p16 = res["p16"]
        y_p84 = res["p84"]

        summary[policy] = {
            "n_samples": int(len(y_true)),
            "mae": float(np.mean(np.abs(y_pred - y_true))),
            "rmse": float(np.sqrt(np.mean((y_pred - y_true) ** 2))),
            "mean_sigma": float(np.mean(y_std)),
            "median_sigma": float(np.median(y_std)),
            "coverage_68": float(np.mean((y_true >= y_p16) & (y_true <= y_p84))),
            "coverage_95": float(np.mean((y_true >= res["p025"]) & (y_true <= res["p975"]))),
        }

    plot_file = outdir / "fzp_true_vs_pred_bootstrap.png"
    print(f"Generating visual assessment plot: {plot_file}...", flush=True)
    make_diagnostic_plot(results, plot_file)

    with (outdir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print("Complete! Summary written to summary.json.", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate f_ZP regression with bootstrap CIs.")
    parser.add_argument("--base", default="src/potluck/tests/v20", help="Base directory of mock datasets")
    parser.add_argument("--outdir", default="src/potluck/tests/v20/processed/fzp_bootstrap", help="Output directory")
    parser.add_argument("--bootstrap", type=int, default=30, help="Number of bootstrap iterations")
    args = parser.parse_args()

    run(base=args.base, outdir=args.outdir, n_bootstrap=args.bootstrap)
